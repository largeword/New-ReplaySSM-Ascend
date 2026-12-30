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

"""A3 GDN forward adapted from release 8c12664c7 and ReplaySSM 190368cd3."""

import torch
from vllm_ascend.attention.gdn import (
    PAD_SLOT_ID,
    AscendGatedDeltaNetAttention,
    AttentionMetadata,
    DeviceOperator,
    GDNAttentionMetadata,
    HardwareCapability,
    _flatten_recurrent_state_indices,
    _get_fla_gdn_prefill_op,
    _get_packed_conv_weights,
    _normalize_causal_cache_indices,
    _rearrange_decode_qkv,
    _split_head_first_conv_output,
    _supports_fused_recurrent_gdn,
    causal_conv1d_fn,
    causal_conv1d_update,
    causal_conv1d_update_varlen,
    chunk_gated_delta_rule,
    clear_ssm_states,
    ensure_gdn_checkpoint_workspace,
    extract_last_width,
    fused_recurrent_gated_delta_rule,
    get_current_hardware_profile,
    get_forward_context,
    get_pcp_group,
    l2norm_fwd,
    maybe_save_kv_layer_to_connector,
    record_attention_compute_start,
    recurrent_gated_delta_rule,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.attention.gdn import run_gdn_checkpoint_prefill as _native_checkpoint_prefill

from replayssm_ascend.integration.model import bound_views
from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import (
    gather_gdn_pending_state,
    materialize_gdn_pending_state,
    reset_gdn_pending_state,
)
from replayssm_ascend.kernels.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from replayssm_ascend.kernels.mamba.state_index import gather_ssm_states, scatter_ssm_states_


def run_gdn_checkpoint_prefill(layer, metadata, *args):
    result = _native_checkpoint_prefill(layer, metadata, *args)
    checkpoint = metadata.checkpoint
    if checkpoint is not None and getattr(layer, "_gdn_replay_layout", None) is not None:
        # Exported checkpoints are materialized. Clear only their header words.
        reset_gdn_pending_state(
            bound_views(layer)[0], checkpoint.state_indices, valid_offsets=checkpoint.checkpoint_offsets
        )
    return result


def _forward_core(
    self,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
):
    """
    Core attention computation (called by custom op).
    """
    forward_context = get_forward_context()
    attn_metadata: AttentionMetadata = forward_context.attn_metadata

    if getattr(self, "_ascend_internal_checkpoint_enabled", False):
        ensure_gdn_checkpoint_workspace(self, mixed_qkv)

    if attn_metadata is None:
        # V1 profile run
        return
    head_sharded_pcp = hasattr(getattr(self, "out_proj", None), "pcp_group")
    if head_sharded_pcp and self.prefix not in attn_metadata:
        # MRV2 profiling may omit the recurrent layers from the metadata.
        return

    # Layerwise KV pool hooks must stay inside the custom op body: the
    # forward() caller region is traced by Dynamo in fullgraph mode, and
    # these side effects (thread locks, connector waits) would break the
    # graph. Waiting here still orders the deferred mamba state copy and
    # the layer load before conv/attention kernels touch mamba state.
    wait_for_kv_layer_from_connector(self.prefix)
    record_attention_compute_start()

    assert isinstance(attn_metadata, dict)
    attn_metadata = attn_metadata[self.prefix]
    assert isinstance(attn_metadata, GDNAttentionMetadata)
    has_spec_decode = attn_metadata.num_spec_decodes > 0
    spec_token_indx = attn_metadata.spec_token_indx
    non_spec_token_indx = attn_metadata.non_spec_token_indx
    spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
    self_kv_cache = self.kv_cache
    ssm_state = self_kv_cache[1]
    replay_state = self_kv_cache[2] if getattr(self, "use_gdn_recoverssm", False) else None
    pending_lens = None
    replay_keys = None
    replay_layout = getattr(self, "_gdn_replay_layout", None)
    if replay_layout is not None:
        pending_lens, replay_state, replay_keys = bound_views(self)
    num_actual_tokens = attn_metadata.num_actual_tokens

    mixed_qkv = mixed_qkv[:num_actual_tokens]
    b = b[:num_actual_tokens]
    a = a[:num_actual_tokens]

    # Both fused recurrent and ReplaySSM verify accept strided token rows.
    use_recoverssm = has_spec_decode and getattr(self, "use_gdn_recoverssm", False)
    use_upstream_recurrent = has_spec_decode and attn_metadata.spec_decode_metadata.use_upstream_recurrent
    recurrent_dt_bias = getattr(self, "_recurrent_dt_bias_fp32", self.dt_bias)
    fuse_recurrent = (
        # The upstream fallback consumes preprocessed gate/beta and Q/K.
        not use_upstream_recurrent
        and not use_recoverssm
        and mixed_qkv.dtype == torch.bfloat16
        and self.head_k_dim == 128
        and self.head_v_dim == 128
        and self.A_log.dtype == torch.float32
        and recurrent_dt_bias is not None
        and recurrent_dt_bias.dtype == torch.float32
        and _supports_fused_recurrent_gdn()
    )

    # 1. Convolution sequence transformation
    conv_weights_T = _get_packed_conv_weights(self)
    if has_spec_decode:
        if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            mixed_qkv_spec = mixed_qkv
            mixed_qkv_non_spec = None
        else:
            mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
            mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
    else:
        mixed_qkv_spec = None
        mixed_qkv_non_spec = mixed_qkv

    checkpoint = attn_metadata.checkpoint
    raw_prefill_qkv = None
    if checkpoint is not None:
        assert mixed_qkv_non_spec is not None
        # Keep the pre-convolution input alive for export; FLA writes a separate output.
        raw_prefill_qkv = mixed_qkv_non_spec[attn_metadata.num_decode_tokens :]

    # FLA's head-first convolution requires one common Q/K/V head width.
    # Other models retain the existing flat-output path.
    conv_head_num = 0
    if self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
        conv_head_num = (2 * self.num_k_heads + self.num_v_heads) // self.tp_size

    # 1.1: Process the multi-query part
    if has_spec_decode:
        spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
        spec_query_start_loc_device = spec_causal_conv1d_meta.query_start_loc
        output_spec = torch.empty_like(mixed_qkv_spec)
        conv_update = (
            causal_conv1d_update_varlen
            if attn_metadata.spec_decode_metadata.use_upstream_conv
            else causal_conv1d_update
        )
        output_spec = conv_update(
            mixed_qkv_spec,
            self_kv_cache[0],
            conv_weights_T,
            bias=self.conv1d.bias,
            activation="silu" if self.activation else None,
            conv_state_indices=_normalize_causal_cache_indices(spec_causal_conv1d_meta.cache_indices),
            num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
            query_start_loc=spec_query_start_loc_device,
            max_query_len=self.num_spec + 1,
            null_block_id=0,
            out=output_spec,
        )
        mixed_qkv_spec = output_spec

    # A head-sharded layer already sees every request in causal order.
    exchange_conv_state = get_pcp_group().world_size > 1 and not head_sharded_pcp
    split_conv = (
        not has_spec_decode
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes > 0
        and not exchange_conv_state
    )
    decode_conv_qkv = None

    # 1.2: Process the remaining part
    if attn_metadata.num_prefills > 0:
        if mixed_qkv_non_spec is not None:
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
            query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
            cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
            initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
            if exchange_conv_state:
                non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
                assert non_spec_query_start_loc is not None
                non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
                width = self.conv_kernel_size
                state_len = width - 1
                num_seqs = non_spec_query_start_loc.shape[0] - 1
                prefill_seq_offset = max(0, num_seqs - attn_metadata.num_prefills)
                prefill_cache_indices = non_spec_state_indices_tensor[prefill_seq_offset:]
                mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
                last_width_prefill_x = extract_last_width(
                    mixed_qkv_non_spec_T, non_spec_query_start_loc[prefill_seq_offset:], state_len
                )
                pcp_rank = get_pcp_group().rank_in_group
                all_last_width_prefill_x = get_pcp_group().all_gather(last_width_prefill_x.unsqueeze(0).contiguous(), 0)
                if pcp_rank > 0 and prefill_cache_indices.shape[0] > 0:
                    self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                        pcp_rank - 1, ...
                    ].transpose(-1, -2)
                mixed_qkv_non_spec_output = causal_conv1d_fn(
                    mixed_qkv_non_spec,
                    conv_weights_T,
                    self.conv1d.bias,
                    conv_states=self_kv_cache[0],
                    query_start_loc=query_start_loc_opt,
                    cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                    has_initial_state=initial_state_mode_opt,
                    activation="silu" if self.activation else None,
                    pad_slot_id=PAD_SLOT_ID,
                    null_block_id=0,
                    head_num=conv_head_num,
                )
                mixed_qkv_non_spec = mixed_qkv_non_spec_output
                if prefill_cache_indices.shape[0] > 0:
                    self_kv_cache[0][prefill_cache_indices, :state_len, :] = all_last_width_prefill_x[
                        -1, ...
                    ].transpose(-1, -2)
            else:
                if split_conv:
                    num_decodes = attn_metadata.num_decodes
                    num_decode_tokens = attn_metadata.num_decode_tokens
                    decode_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
                    decode_input = mixed_qkv_non_spec[:num_decode_tokens]
                    decode_output = causal_conv1d_update(
                        decode_input,
                        self_kv_cache[0],
                        conv_weights_T,
                        bias=self.conv1d.bias,
                        activation="silu" if self.activation else None,
                        conv_state_indices=_normalize_causal_cache_indices(decode_meta.cache_indices[:num_decodes]),
                        query_start_loc=decode_meta.query_start_loc[: num_decodes + 1],
                        max_query_len=1,
                        null_block_id=0,
                        out=torch.empty_like(decode_input),
                    )
                    decode_conv_qkv = _rearrange_decode_qkv(
                        decode_output,
                        self.key_dim // self.tp_size,
                        self.value_dim // self.tp_size,
                        self.head_k_dim,
                        self.head_v_dim,
                        allow_strided=fuse_recurrent,
                    )
                    mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens:]
                    prefill_starts = attn_metadata.prefill_query_start_loc
                    if prefill_starts.numel() != query_start_loc_opt.numel() - num_decodes:
                        # Convolution retains rows omitted by the recurrence.
                        query_start_loc_opt = query_start_loc_opt[num_decodes:] - num_decode_tokens
                    else:
                        query_start_loc_opt = prefill_starts
                    cache_indices_opt = cache_indices_opt[num_decodes:]
                    if initial_state_mode_opt is not None:
                        initial_state_mode_opt = initial_state_mode_opt[num_decodes:]
                mixed_qkv_non_spec_output = causal_conv1d_fn(
                    mixed_qkv_non_spec,
                    conv_weights_T,
                    self.conv1d.bias,
                    conv_states=self_kv_cache[0],
                    query_start_loc=query_start_loc_opt,
                    cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                    has_initial_state=initial_state_mode_opt,
                    activation="silu" if self.activation else None,
                    pad_slot_id=PAD_SLOT_ID,
                    null_block_id=0,
                    head_num=conv_head_num,
                )
                mixed_qkv_non_spec = mixed_qkv_non_spec_output
    elif attn_metadata.num_decodes > 0:
        non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
        non_spec_query_start_loc_device = non_spec_causal_conv1d_meta.query_start_loc
        output_non_spec = torch.empty_like(mixed_qkv_non_spec)
        output_non_spec = causal_conv1d_update(
            mixed_qkv_non_spec,
            self_kv_cache[0],
            conv_weights_T,
            bias=self.conv1d.bias,
            activation="silu" if self.activation else None,
            conv_state_indices=_normalize_causal_cache_indices(non_spec_causal_conv1d_meta.cache_indices),
            query_start_loc=non_spec_query_start_loc_device,
            max_query_len=1,
            null_block_id=0,
            out=output_non_spec,
        )
        mixed_qkv_non_spec = output_non_spec
    else:
        mixed_qkv_non_spec = None

    if mixed_qkv_spec is not None:
        query_spec, key_spec, value_spec = _rearrange_decode_qkv(
            mixed_qkv_spec,
            self.key_dim // self.tp_size,
            self.value_dim // self.tp_size,
            self.head_k_dim,
            self.head_v_dim,
            allow_strided=fuse_recurrent or use_recoverssm,
        )
    else:
        query_spec, key_spec, value_spec = None, None, None
    if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
        query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
            mixed_qkv_non_spec,
            self.num_k_heads // self.tp_size,
            self.num_v_heads // self.tp_size,
        )
    elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:
        query_non_spec, key_non_spec, value_non_spec = _rearrange_decode_qkv(
            mixed_qkv_non_spec,
            self.key_dim // self.tp_size,
            self.value_dim // self.tp_size,
            self.head_k_dim,
            self.head_v_dim,
            allow_strided=fuse_recurrent,
        )
    else:
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)

    # 2. Recurrent attention. RecoverSSM keeps its own preprocessing;
    # native recurrent fusion consumes raw projections for decode.
    recurrent_fusion_kwargs = {}
    if fuse_recurrent:
        recurrent_fusion_kwargs = {
            "use_qk_l2norm_in_kernel": True,
            "use_gate_in_kernel": True,
            "use_beta_sigmoid_in_kernel": True,
            "A_log": self.A_log,
            "dt_bias": recurrent_dt_bias,
        }
    has_non_spec_tokens = attn_metadata.num_prefills > 0 or attn_metadata.num_decodes > 0
    is_mixed_batch = has_spec_decode and has_non_spec_tokens

    a_spec = b_spec = None
    g_spec = beta_spec = None
    g_non_spec = beta_non_spec = None

    if use_recoverssm:
        # Verify computes its own gates from the raw projections.
        a_spec, b_spec = a, b
        if is_mixed_batch:
            a_spec = a.index_select(0, spec_token_indx)
            b_spec = b.index_select(0, spec_token_indx)
            g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                self.A_log,
                a.index_select(0, non_spec_token_indx),
                b.index_select(0, non_spec_token_indx),
                self.dt_bias,
            )
    else:
        if fuse_recurrent:
            g, beta = a.unsqueeze(0), b.unsqueeze(0)
        else:
            g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
        if is_mixed_batch:
            g_spec = g.index_select(1, spec_token_indx)
            beta_spec = beta.index_select(1, spec_token_indx)
            g_non_spec = g.index_select(1, non_spec_token_indx)
            beta_non_spec = beta.index_select(1, non_spec_token_indx)
        elif has_spec_decode:
            g_spec, beta_spec = g, beta
        else:
            g_non_spec, beta_non_spec = g, beta

    split_non_spec = not has_spec_decode and attn_metadata.num_prefills > 0 and attn_metadata.num_decodes > 0
    num_decode_tokens = attn_metadata.num_decode_tokens

    direct_out = None
    # 2.1: Process the multi-query part
    if has_spec_decode:
        if use_recoverssm:
            assert a_spec is not None
            assert b_spec is not None
            replay_kwargs = (
                {
                    "pending_lens": pending_lens,
                    "replay_capacity": replay_layout.capacity,
                    "replay_keys": replay_keys,
                }
                if replay_layout is not None
                else {}
            )
            # Pure decode can write directly into the preallocated output.
            if not is_mixed_batch:
                dest = core_attn_out[:num_actual_tokens].unsqueeze(0)
                if dest.shape == value_spec.shape and dest.dtype == value_spec.dtype and dest.is_contiguous():
                    direct_out = dest
            core_attn_out_spec = gdn_recoverssm_verify(
                self.A_log,
                a_spec,
                b_spec,
                self.dt_bias,
                query_spec,
                key_spec,
                value_spec,
                checkpoint_state=ssm_state,
                replay_cache=replay_state,
                query_start_loc=spec_causal_conv1d_meta.query_start_loc,
                state_indices=spec_state_indices_tensor[:, 0],
                spec_query_len=self.num_spec + 1,
                out=direct_out,
                **replay_kwargs,
            )
        else:
            assert g_spec is not None
            assert beta_spec is not None
            if not fuse_recurrent:
                query_spec = l2norm_fwd(query_spec)
                key_spec = l2norm_fwd(key_spec)
            if use_upstream_recurrent:
                # The native packed-index API bounds accepted_prev by the
                # current query length. Reuse vLLM's strided state-table API
                # for adaptive graphs, whose next query may be only one token.
                core_attn_out_spec, _ = fused_recurrent_gated_delta_rule(
                    q=query_spec,
                    k=key_spec,
                    v=value_spec,
                    g=g_spec,
                    beta=beta_spec,
                    scale=key_spec.shape[-1] ** -0.5,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_causal_conv1d_meta.query_start_loc,
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
                )
            else:
                actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
                core_attn_out_spec = recurrent_gated_delta_rule(
                    query_spec.squeeze(0),
                    key_spec.squeeze(0),
                    value_spec.squeeze(0),
                    ssm_state,
                    g=g_spec.squeeze(0),
                    beta=beta_spec.squeeze(0),
                    scale=key_spec.shape[-1] ** -0.5,
                    actual_seq_lengths=actual_seq_lengths,
                    ssm_state_indices=(
                        spec_state_indices_tensor
                        if attn_metadata.spec_decode_metadata.use_native_2d_state_indices
                        else _flatten_recurrent_state_indices(
                            spec_state_indices_tensor,
                            query_spec.shape[1],
                            spec_causal_conv1d_meta.query_start_loc,
                        )
                    ),
                    num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
                    **recurrent_fusion_kwargs,
                ).unsqueeze(0)
    else:
        core_attn_out_spec, last_recurrent_state = None, None

    # Active decodes normally use RecoverSSM even with no drafts. Keep the
    # ordinary recurrent fallback correct when metadata routes a row here.
    if replay_layout is not None and attn_metadata.num_decodes > 0:
        materialize_gdn_pending_state(
            ssm_state,
            replay_state,
            pending_lens,
            _flatten_recurrent_state_indices(non_spec_state_indices_tensor, num_decode_tokens),
            spec_query_len=self.num_spec + 1,
            replay_capacity=replay_layout.capacity,
            replay_keys=replay_keys,
        )

    # 2.2: Process non-spec-decode part in mixed non-spec batches
    if split_non_spec:
        assert g_non_spec is not None
        assert beta_non_spec is not None
        if split_conv:
            assert decode_conv_qkv is not None
            query_decode, key_decode, value_decode = decode_conv_qkv
        else:
            query_decode = query_non_spec[:, :num_decode_tokens]
            key_decode = key_non_spec[:, :num_decode_tokens]
            value_decode = value_non_spec[:, :num_decode_tokens]
        actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
        if not fuse_recurrent:
            query_decode = l2norm_fwd(query_decode.contiguous())
            key_decode = l2norm_fwd(key_decode.contiguous())
        core_attn_out_decode = recurrent_gated_delta_rule(
            query_decode.squeeze(0),
            key_decode.squeeze(0),
            value_decode.squeeze(0),
            ssm_state,
            g=g_non_spec[:, :num_decode_tokens].squeeze(0),
            beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
            scale=key_decode.shape[-1] ** -0.5,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                non_spec_state_indices_tensor,
                num_decode_tokens,
            ),
            **recurrent_fusion_kwargs,
        ).unsqueeze(0)
    else:
        core_attn_out_decode = None

    # 2.3: Process the remaining part
    if attn_metadata.num_prefills > 0:
        prefill_query_start_loc = attn_metadata.prefill_query_start_loc
        prefill_state_indices = attn_metadata.prefill_state_indices
        prefill_has_initial_state = attn_metadata.prefill_has_initial_state
        assert prefill_query_start_loc is not None
        assert prefill_state_indices is not None
        assert prefill_has_initial_state is not None
        assert g_non_spec is not None
        assert beta_non_spec is not None
        # Restore pending records directly into the initial-state gather.
        # The cache/header remain unchanged until the final scatter, which
        # publishes a complete prefill checkpoint and clears its count in
        # the same launch. Fresh pages never read stale replay headers.
        gather_prefill_state = gather_ssm_states
        gather_prefill_kwargs = {}
        scatter_prefill_kwargs = {}
        if replay_layout is not None:
            gather_prefill_state = gather_gdn_pending_state
            gather_prefill_kwargs = {
                "replay_state": replay_state,
                "replay_keys": replay_keys,
                "pending_lens": pending_lens,
                "spec_query_len": self.num_spec + 1,
                "replay_capacity": replay_layout.capacity,
            }
            scatter_prefill_kwargs = {"pending_lens": pending_lens}
        if split_non_spec:
            if not split_conv:
                query_non_spec = query_non_spec[:, num_decode_tokens:]
                key_non_spec = key_non_spec[:, num_decode_tokens:]
                value_non_spec = value_non_spec[:, num_decode_tokens:]
            g_non_spec = g_non_spec[:, num_decode_tokens:]
            beta_non_spec = beta_non_spec[:, num_decode_tokens:]

        if fuse_recurrent:
            g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                self.A_log,
                g_non_spec.squeeze(0).contiguous(),
                beta_non_spec.squeeze(0).contiguous(),
                self.dt_bias,
            )

        # Both fused prefill kernels (torch_npu.npu_chunk_gated_delta_rule and
        # fla_npu's chunk_gated_delta_rule_fwd) only support bfloat16 inputs.
        # Gate on the model dtype so fp16 models (e.g. ColQwen3.5) fall back
        # to the Triton pipeline instead of hitting an aclnn dtype error.
        use_checkpoint_prefill = (
            getattr(self, "_ascend_internal_checkpoint_enabled", False) and self._exports_checkpoints
        )
        supports_fused_prefill = (
            query_non_spec.dtype == torch.bfloat16
            and not use_checkpoint_prefill
            and (head_sharded_pcp or get_pcp_group().world_size == 1)
        )
        use_fla_gdn_prefill = supports_fused_prefill and get_current_hardware_profile().supports(
            HardwareCapability.FLA_GDN_PREFILL
        )
        fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
        # The built-in fused operator is NPU-only. Keep CPU/unit-test
        # dispatch on the Triton-compatible path even when its availability
        # probe was cached globally.
        use_fused_chunk = (
            fla_gdn_prefill_op is None
            and supports_fused_prefill
            and query_non_spec.device.type != "cpu"
            and AscendGatedDeltaNetAttention._probe_fused_chunk()
        )
        # Keep the same numerical recurrence on cold requests and
        # cache-hit tails, even when the tail creates no new checkpoint.
        if use_checkpoint_prefill:
            initial_state = gather_prefill_state(
                ssm_state, prefill_state_indices, prefill_has_initial_state, **gather_prefill_kwargs
            )
            core_attn_out_non_spec, last_recurrent_state = run_gdn_checkpoint_prefill(
                self,
                attn_metadata,
                raw_prefill_qkv,
                query_non_spec,
                key_non_spec,
                value_non_spec,
                g_non_spec,
                beta_non_spec,
                initial_state,
            )
            scatter_ssm_states_(
                ssm_state,
                prefill_state_indices,
                last_recurrent_state.to(ssm_state.dtype),
                **scatter_prefill_kwargs,
            )
        elif fla_gdn_prefill_op is not None:
            initial_state = gather_prefill_state(
                ssm_state,
                prefill_state_indices,
                prefill_has_initial_state,
                **gather_prefill_kwargs,
            )
            # The A5 chunk32 kernel applies sigmoid internally: pass raw b,
            # while decode and other prefill routes keep the processed beta.
            # beta = sigmoid(b); dt_bias belongs only to the decay gate
            # g = -exp(A_log) * softplus(a + dt_bias), computed above.
            beta_fla = beta_non_spec
            if get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32):
                beta_fla = b.unsqueeze(0)
                if has_spec_decode:
                    beta_fla = beta_fla.index_select(1, non_spec_token_indx)
                if split_non_spec:
                    beta_fla = beta_fla[:, num_decode_tokens:]
            (core_attn_out_non_spec, last_recurrent_state) = DeviceOperator.fla_gdn_prefill(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_fla,
                initial_state=initial_state,
                scale=key_non_spec.shape[-1] ** -0.5,
                prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                fused_fwd=fla_gdn_prefill_op,
            )
            scatter_ssm_states_(
                ssm_state,
                prefill_state_indices,
                last_recurrent_state.to(ssm_state.dtype).contiguous(),
                **scatter_prefill_kwargs,
            )
        elif use_fused_chunk:
            # Gather only the selected rows. Generic advanced indexing first
            # materializes the complete cache when ssm_state has a padded
            # batch stride under the hybrid KV-cache manager.
            initial_state = gather_prefill_state(
                ssm_state,
                prefill_state_indices,
                prefill_has_initial_state,
                output_dtype=torch.bfloat16,
                **gather_prefill_kwargs,
            )
            core_attn_out_non_spec, last_recurrent_state = AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                cu_seqlens=prefill_query_start_loc,
                scale=key_non_spec.shape[-1] ** -0.5,
            )
            scatter_ssm_states_(
                ssm_state,
                prefill_state_indices,
                last_recurrent_state,
                **scatter_prefill_kwargs,
            )
        else:
            # Under the hybrid KV-cache manager the state cache is a view
            # over padded physical pages, so ``ssm_state[indices]`` would
            # first copy the entire cache on NPU. Gather only the selected
            # rows there. Deferred replay also needs gather/scatter to
            # reconstruct pending state and clear the final page header.
            # Other packed contiguous caches keep the plain index.
            padded_state = replay_layout is not None or ssm_state.stride(0) != ssm_state[0].numel()
            if padded_state:
                initial_state = gather_prefill_state(
                    ssm_state,
                    prefill_state_indices,
                    prefill_has_initial_state,
                    **gather_prefill_kwargs,
                )
            else:
                initial_state = ssm_state[prefill_state_indices]
                clear_ssm_states(initial_state, prefill_has_initial_state)
            (core_attn_out_non_spec, last_recurrent_state) = chunk_gated_delta_rule(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state.transpose(-1, -2).contiguous(),
                output_final_state=True,
                cu_seqlens=prefill_query_start_loc,
                prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            final_state = last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
            if padded_state:
                scatter_ssm_states_(ssm_state, prefill_state_indices, final_state, **scatter_prefill_kwargs)
            else:
                ssm_state[prefill_state_indices] = final_state
        if split_non_spec:
            core_attn_out_non_spec = torch.cat(
                [core_attn_out_decode, core_attn_out_non_spec],
                dim=1,
            )
    elif attn_metadata.num_decodes > 0:
        actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
        if not fuse_recurrent:
            query_non_spec = l2norm_fwd(query_non_spec)
            key_non_spec = l2norm_fwd(key_non_spec)
        core_attn_out_non_spec = recurrent_gated_delta_rule(
            query_non_spec.squeeze(0),
            key_non_spec.squeeze(0),
            value_non_spec.squeeze(0),
            ssm_state,
            g=g_non_spec.squeeze(0) if g_non_spec is not None else g_non_spec,
            beta=beta_non_spec.squeeze(0) if beta_non_spec is not None else beta_non_spec,
            scale=key_non_spec.shape[-1] ** -0.5,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                non_spec_state_indices_tensor,
                num_decode_tokens,
            ),
            **recurrent_fusion_kwargs,
        ).unsqueeze(0)
    else:
        core_attn_out_non_spec, last_recurrent_state = None, None

    # Only the live prefix belongs to this invocation. Leave graph padding alone.
    dest = core_attn_out[:num_actual_tokens]
    if has_spec_decode and core_attn_out_non_spec is not None:
        dest.index_copy_(0, spec_token_indx, core_attn_out_spec.squeeze(0).to(dest.dtype))
        dest.index_copy_(0, non_spec_token_indx, core_attn_out_non_spec.squeeze(0).to(dest.dtype))
    elif has_spec_decode:
        if direct_out is None:
            dest.copy_(core_attn_out_spec.squeeze(0))
    else:
        dest.copy_(core_attn_out_non_spec.squeeze(0))
    maybe_save_kv_layer_to_connector(self.prefix, [])
