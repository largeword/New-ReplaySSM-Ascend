#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Deferred GDN core for Ascend Qwen layers using linear speculative decoding.

The Ascend custom op owns projections and the stable graph output. This core
uses ReplaySSM's packed page for verification, decode and prefill, then applies
the same gated normalization as the Ascend core before returning to projection.
"""

import torch
from vllm_ascend.attention.gdn import (
    PAD_SLOT_ID,
    AscendGatedDeltaNetAttention,
    DeviceOperator,
    GDNAttentionMetadata,
    HardwareCapability,
    _flatten_recurrent_state_indices,
    _get_fla_gdn_prefill_op,
    _get_packed_conv_weights,
    _normalize_causal_cache_indices,
    _rearrange_decode_qkv,
    _split_head_first_conv_output,
    causal_conv1d_fn,
    causal_conv1d_update,
    causal_conv1d_update_varlen,
    chunk_gated_delta_rule,
    ensure_gdn_checkpoint_workspace,
    gdn_layer_norm_scatter_npu,
    get_current_hardware_profile,
    get_forward_context,
    l2norm_fwd,
    maybe_save_kv_layer_to_connector,
    recurrent_gated_delta_rule,
    run_gdn_checkpoint_prefill,
    wait_for_kv_layer_from_connector,
)

from replayssm_ascend.integration.model import bound_views
from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import (
    gather_gdn_pending_state,
    materialize_gdn_pending_state,
    reset_gdn_pending_state,
)
from replayssm_ascend.kernels.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from replayssm_ascend.kernels.mamba.state_index import scatter_ssm_states_

try:
    from vllm_ascend.attention.gdn import _supports_fused_recurrent_gdn
except ImportError:
    # Older Ascend builds only provide the preprocessed recurrent operation.
    def _supports_fused_recurrent_gdn():
        return False


def _decode_qkv(layer, packed, *, allow_strided):
    return _rearrange_decode_qkv(
        packed,
        layer.key_dim // layer.tp_size,
        layer.value_dim // layer.tp_size,
        layer.head_k_dim,
        layer.head_v_dim,
        allow_strided=allow_strided,
    )


def _verify(layer, meta, qkv, a, b, weights, views, direct_out):
    conv = meta.spec_decode_metadata.spec_causal_conv1d
    update = causal_conv1d_update_varlen if meta.spec_decode_metadata.use_upstream_conv else causal_conv1d_update
    packed = update(
        qkv,
        layer.kv_cache[0],
        weights,
        bias=layer.conv1d.bias,
        activation="silu" if layer.activation else None,
        conv_state_indices=_normalize_causal_cache_indices(conv.cache_indices),
        num_accepted_tokens=conv.num_accepted_tokens,
        query_start_loc=conv.query_start_loc,
        max_query_len=layer.num_spec + 1,
        null_block_id=0,
        out=torch.empty_like(qkv),
    )
    q, k, v = _decode_qkv(layer, packed, allow_strided=True)
    if direct_out is not None and (
        direct_out.shape != v.shape or direct_out.dtype != v.dtype or not direct_out.is_contiguous()
    ):
        direct_out = None

    # Ascend's native verifier (including its fused norm and TileLang paths)
    # addresses a different replay page. Keep the pending prefix read-only.
    pending, records, keys = views
    output = gdn_recoverssm_verify(
        layer.A_log,
        a,
        b,
        layer.dt_bias,
        q,
        k,
        v,
        checkpoint_state=layer.kv_cache[1],
        replay_cache=records,
        query_start_loc=conv.query_start_loc,
        state_indices=meta.spec_state_indices_tensor[:, 0],
        spec_query_len=layer.num_spec + 1,
        out=direct_out,
        pending_lens=pending,
        replay_capacity=layer._gdn_replay_layout.capacity,
        replay_keys=keys,
    )
    return output.squeeze(0), output is direct_out


def _decode(layer, meta, qkv, a, b, weights, views):
    """Consume pending steps when a row falls back to ordinary decode."""
    decode = meta.non_spec_decode_metadata
    conv = decode.causal_conv1d
    indices = conv.cache_indices
    starts = conv.query_start_loc
    if meta.num_prefills:
        indices = indices[: meta.num_decodes]
        starts = starts[: meta.num_decodes + 1]
    packed = causal_conv1d_update(
        qkv,
        layer.kv_cache[0],
        weights,
        bias=layer.conv1d.bias,
        activation="silu" if layer.activation else None,
        conv_state_indices=_normalize_causal_cache_indices(indices),
        query_start_loc=starts,
        max_query_len=1,
        null_block_id=0,
        out=torch.empty_like(qkv),
    )
    state_indices = _flatten_recurrent_state_indices(meta.non_spec_state_indices_tensor, meta.num_decode_tokens)
    pending, records, keys = views
    materialize_gdn_pending_state(
        layer.kv_cache[1],
        records,
        pending,
        state_indices,
        spec_query_len=layer.num_spec + 1,
        replay_capacity=layer._gdn_replay_layout.capacity,
        replay_keys=keys,
    )

    dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    fused = (
        not meta.num_spec_decodes
        and packed.dtype == torch.bfloat16
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.A_log.dtype == torch.float32
        and dt_bias is not None
        and dt_bias.dtype == torch.float32
        and _supports_fused_recurrent_gdn()
    )
    q, k, v = _decode_qkv(layer, packed, allow_strided=fused)
    kwargs = {}
    if fused:
        g, beta = a, b
        kwargs = dict(
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=layer.A_log,
            dt_bias=dt_bias,
        )
    else:
        g, beta = DeviceOperator.fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
        g, beta = g.squeeze(0), beta.squeeze(0)
        q, k = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    return recurrent_gated_delta_rule(
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        layer.kv_cache[1],
        g=g,
        beta=beta,
        scale=k.shape[-1] ** -0.5,
        actual_seq_lengths=decode.actual_seq_lengths,
        ssm_state_indices=state_indices,
        **kwargs,
    )


def _prefill(layer, meta, qkv, a, b, weights, views):
    """Gather deferred prefixes and publish the final state and zero count together."""
    conv = meta.non_spec_prefill_metadata.causal_conv1d
    starts, indices, initial = conv.query_start_loc, conv.cache_indices, conv.initial_state_mode
    if meta.num_decodes:
        # A split batch keeps decode rows in the convolution metadata only.
        n = meta.num_decodes
        starts = (
            meta.prefill_query_start_loc
            if meta.prefill_query_start_loc.numel() == starts.numel() - n
            else starts[n:] - meta.num_decode_tokens
        )
        indices = indices[n:]
        if initial is not None:
            initial = initial[n:]
    head_num = 0
    if layer.head_k_dim == layer.head_v_dim and layer.head_k_dim % 16 == 0:
        head_num = (2 * layer.num_k_heads + layer.num_v_heads) // layer.tp_size
    packed = causal_conv1d_fn(
        qkv,
        weights,
        layer.conv1d.bias,
        conv_states=layer.kv_cache[0],
        query_start_loc=starts,
        cache_indices=_normalize_causal_cache_indices(indices),
        has_initial_state=initial,
        activation="silu" if layer.activation else None,
        pad_slot_id=PAD_SLOT_ID,
        null_block_id=0,
        head_num=head_num,
    )
    if head_num:
        q, k, v = _split_head_first_conv_output(
            packed, layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
        )
    else:
        q, k, v = layer.rearrange_mixed_qkv(packed)

    export = getattr(layer, "_ascend_internal_checkpoint_enabled", False) and layer._exports_checkpoints
    profile = get_current_hardware_profile()
    fla = None
    if not export and q.dtype == torch.bfloat16 and profile.supports(HardwareCapability.FLA_GDN_PREFILL):
        fla = _get_fla_gdn_prefill_op()
    # The Chunk32 kernels apply sigmoid internally, including during checkpoint export.
    raw_beta = (export and getattr(layer, "_ascend_checkpoint_chunk32", False)) or (
        fla is not None and profile.supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32)
    )
    g, beta = DeviceOperator.fused_gdn_gating(
        layer.A_log, a.contiguous(), b.contiguous(), layer.dt_bias, output_raw_beta=raw_beta
    )
    fused_chunk = (
        not export
        and fla is None
        and q.dtype == torch.bfloat16
        and q.device.type != "cpu"
        and AscendGatedDeltaNetAttention._probe_fused_chunk()
    )
    pending, records, keys = views
    state = layer.kv_cache[1]
    initial_state = gather_gdn_pending_state(
        state,
        meta.prefill_state_indices,
        meta.prefill_has_initial_state,
        replay_state=records,
        replay_keys=keys,
        pending_lens=pending,
        spec_query_len=layer.num_spec + 1,
        replay_capacity=layer._gdn_replay_layout.capacity,
        output_dtype=torch.bfloat16 if fused_chunk else None,
    )
    if export:
        output, final = run_gdn_checkpoint_prefill(
            layer, meta, qkv if meta.checkpoint is not None else None, q, k, v, g, beta, initial_state
        )
        if meta.checkpoint is not None:
            reset_gdn_pending_state(
                pending, meta.checkpoint.state_indices, valid_offsets=meta.checkpoint.checkpoint_offsets
            )
    elif fla is not None:
        output, final = DeviceOperator.fla_gdn_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            scale=k.shape[-1] ** -0.5,
            prebuilt_meta=meta.non_spec_prefill_metadata.chunk,
            fused_fwd=fla,
        )
    elif fused_chunk:
        output, final = AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=meta.prefill_query_start_loc,
            scale=k.shape[-1] ** -0.5,
        )
    else:
        output, final = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            output_final_state=True,
            cu_seqlens=meta.prefill_query_start_loc,
            prebuilt_meta=meta.non_spec_prefill_metadata.chunk,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        final = final.transpose(-1, -2)
    scatter_ssm_states_(state, meta.prefill_state_indices, final.contiguous(), pending_lens=pending)
    return output.squeeze(0)


def _forward_core(
    self,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    z: torch.Tensor | None = None,
    norm_scatter_out: torch.Tensor | None = None,
    norm_scatter_idx: torch.Tensor | None = None,
    norm_scatter_mask: torch.Tensor | None = None,
    restore_idx: torch.Tensor | None = None,
    *,
    skip_spec: bool = False,
) -> None:
    """Compute the live rows of one deferred GDN layer inside the Ascend custom op."""
    metadata = get_forward_context().attn_metadata
    if getattr(self, "_ascend_internal_checkpoint_enabled", False):
        ensure_gdn_checkpoint_workspace(self, mixed_qkv)
    if metadata is None or (hasattr(getattr(self, "out_proj", None), "pcp_group") and self.prefix not in metadata):
        return  # Profiling can omit recurrent layers.

    meta = metadata[self.prefix]
    assert isinstance(meta, GDNAttentionMetadata)
    if skip_spec or (meta.num_spec_decodes and getattr(self, "tree_state", None) is not None):
        raise ValueError("Deferred GDN requires linear verification in the Ascend attention core")
    if norm_scatter_out is not None and (z is None or norm_scatter_idx is None or norm_scatter_mask is None):
        raise ValueError("GDN norm-scatter output requires gates, scatter indices and validity")
    if restore_idx is not None and z is None:
        raise ValueError("GDN gate restoration requires z")

    # Keep waits and saves inside the custom op. Pending records must be read
    # only after the connector and any postponed state copy have completed.
    wait_for_kv_layer_from_connector(self.prefix)
    if not (meta.num_spec_decodes or meta.num_decodes or meta.num_prefills):
        maybe_save_kv_layer_to_connector(self.prefix, [])
        return
    views = bound_views(self)
    weights = _get_packed_conv_weights(self)
    live = meta.num_actual_tokens
    dest = core_attn_out[:live]
    x, a, b = mixed_qkv[:live], a[:live], b[:live]
    mixed = meta.num_spec_decodes > 0 and (meta.num_prefills > 0 or meta.num_decodes > 0)
    wrote_dest = False

    if meta.num_spec_decodes:
        if mixed:
            spec = meta.spec_token_indx
            qkv_spec, a_spec, b_spec = x.index_select(0, spec), a.index_select(0, spec), b.index_select(0, spec)
            other = meta.non_spec_token_indx
            x, a, b = x.index_select(0, other), a.index_select(0, other), b.index_select(0, other)
        else:
            qkv_spec, a_spec, b_spec = x, a, b
        # The norm kernel needs an independent input. Only the ungated,
        # uniform decode path can verify directly into the graph output.
        direct_out = dest.unsqueeze(0) if z is None and not mixed else None
        spec_out, wrote_dest = _verify(self, meta, qkv_spec, a_spec, b_spec, weights, views, direct_out)

    if meta.num_decodes:
        n = meta.num_decode_tokens if meta.num_prefills else x.shape[0]
        other_out = _decode(self, meta, x[:n], a[:n], b[:n], weights, views)
        x, a, b = x[n:], a[n:], b[n:]
    if meta.num_prefills:
        prefill = _prefill(self, meta, x, a, b, weights, views)
        other_out = torch.cat((other_out, prefill), dim=0) if meta.num_decodes else prefill

    if mixed:
        recurrent = dest if z is None else torch.empty_like(dest, memory_format=torch.contiguous_format)
        recurrent.index_copy_(0, meta.spec_token_indx, spec_out.to(recurrent.dtype))
        recurrent.index_copy_(0, meta.non_spec_token_indx, other_out.to(recurrent.dtype))
        wrote_dest = recurrent is dest
    elif meta.num_spec_decodes:
        recurrent = spec_out
    else:
        recurrent = other_out

    # Main's projection consumes the normalized output. Leave graph padding
    # untouched and preserve the packed gate order until the norm operation.
    if z is None:
        if not wrote_dest:
            dest.copy_(recurrent)
    elif norm_scatter_out is not None or restore_idx is not None:
        if norm_scatter_out is None:
            norm_scatter_out = dest
            restore_idx = restore_idx[:live]
            norm_scatter_idx = norm_scatter_mask = None
        gdn_layer_norm_scatter_npu(
            recurrent,
            z if restore_idx is not None else z[:live],
            self.norm.weight.contiguous(),
            self.norm.eps,
            norm_scatter_idx,
            norm_scatter_mask,
            activation=self.norm.activation,
            out=norm_scatter_out,
            restore_idx=restore_idx,
        )
    else:
        self.norm.forward_oot(recurrent, z[:live], out=dest)
    maybe_save_kv_layer_to_connector(self.prefix, [])
