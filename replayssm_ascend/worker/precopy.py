# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM-Ascend ReplaySSM 190368cd3.
"""Bind a three-component copy only to the active GDN model's MRv2 context."""

from functools import wraps

import torch

from replayssm_ascend.integration.model import use_gdn_deferred_flush
from replayssm_ascend.kernels.mamba.precopy import (
    GDN_STATE_KIND_CHECKPOINT,
    GDN_STATE_KIND_NONE,
    GDN_STATE_KIND_REPLAY,
    precopy_mamba_align_fused_kernel,
)
from replayssm_ascend.layout import GDNReplayLayout


class _GDNPrecopyContext:
    """Keep vLLM's slotted context and its captured buffers local to this worker."""

    __slots__ = ("_ctx", "state_kinds", "geometry")

    def __init__(self, ctx, state_kinds, geometry):
        self._ctx = ctx
        self.state_kinds = state_kinds
        self.geometry = geometry

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def run_fused_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        ctx = self._ctx
        if not ctx.is_initialized or num_reqs == 0:
            return
        # The upstream 16-tile grid can exceed the A3 coreDim limit.
        tiles = 1
        precopy_mamba_align_fused_kernel[(num_reqs, ctx.num_states, tiles)](
            state_idx_gpu,
            src_col_gpu,
            token_bias_gpu,
            ctx.block_table_ptrs,
            ctx.block_table_stride_req,
            ctx.state_base_addrs,
            ctx.state_block_strides,
            ctx.state_elem_sizes,
            ctx.state_inner_sizes,
            ctx.state_conv_widths,
            ctx.state_group_indices,
            ctx.state_dim_row_count,
            ctx.state_dim_row_stride,
            idx_mapping,
            num_reqs,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None,
            ZERO_TEMPORAL_TOKEN_BIAS=ctx.replayssm is not None,
            TEMPORAL_TILES=tiles,
            gdn_state_kind_ptr=self.state_kinds,
            GDN_REPLAY_GEOMETRY=self.geometry,
        )


def _bind_descriptors(state, cache_config):
    from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.worker import mamba_utils

    if state._mamba_state_copy_funcs is not None:
        return
    groups = mamba_utils.get_mamba_groups(cache_config)
    types = {spec.mamba_type for spec in groups}
    funcs = dict(state.model.get_mamba_state_copy_funcs(types))
    gdn = MambaAttentionBackendEnum.GDN_ATTN
    if gdn in types:
        if len(funcs[gdn]) != 2:
            raise RuntimeError("Expected convolution and checkpoint descriptors before replay binding")
        funcs[gdn] = (*funcs[gdn], get_temporal_copy_spec)
    mamba_utils.validate_mamba_state_copy_funcs(groups, funcs)
    state._mamba_state_copy_funcs = funcs


def _bind_precopy(state, ctx, cache_config):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.worker import mamba_utils

    if ctx is None or not ctx.is_initialized or isinstance(ctx, _GDNPrecopyContext):
        return ctx
    layers = state.vllm_config.compilation_config.static_forward_context
    kinds = []
    layout = None
    for group_id in ctx.mamba_group_ids:
        group = cache_config.kv_cache_groups[group_id]
        for name in group.layer_names:
            spec = mamba_utils._get_mamba_spec_for_layer(group, name)
            layer = layers[name]
            funcs = mamba_utils._get_mamba_gpu_state_copy_funcs(spec, layer, state._mamba_state_copy_funcs)
            if spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN:
                kinds.extend([GDN_STATE_KIND_NONE] * len(funcs))
                continue
            current = getattr(layer, "_gdn_replay_layout", None)
            if not isinstance(current, GDNReplayLayout) or len(funcs) != 3:
                raise ValueError("Missing GDN third component or layout")
            if layout is not None and layout != current:
                raise ValueError("Inconsistent GDN layout across layers")
            current.unpack(layer.kv_cache[2])
            layout = current
            kinds.extend((GDN_STATE_KIND_NONE, GDN_STATE_KIND_CHECKPOINT, GDN_STATE_KIND_REPLAY))
    if len(kinds) != ctx.num_states or layout is None:
        raise RuntimeError("ReplaySSM state descriptors do not match MRv2 cache binding")
    geometry = (
        layout.flush_threshold,
        layout.num_value_heads,
        layout.num_key_heads,
        layout.record_width,
        layout.key_dim,
        layout.records_offset_elements,
        layout.record_head_stride_elements,
        layout.keys_offset_elements,
        layout.key_head_stride_elements,
    )
    return _GDNPrecopyContext(ctx, torch.tensor(kinds, dtype=torch.int32, device=state.device), geometry)


def install_worker(module):
    cls = module.AscendMambaHybridModelState
    init = cls.initialize_kv_cache
    ensure = cls._ensure_align_ctx

    @wraps(init)
    def initialize(self, kv_cache_config, block_tables):
        enabled = self.mamba_prefix_caching and use_gdn_deferred_flush(self.vllm_config)
        if enabled:
            _bind_descriptors(self, kv_cache_config)
        result = init(self, kv_cache_config, block_tables)
        if enabled:
            self._mamba_ctx = _bind_precopy(self, self._mamba_ctx, kv_cache_config)
        return result

    @wraps(ensure)
    def ensure_context(self, kv_cache_config, mamba_group_ids, block_tables):
        if isinstance(self._mamba_ctx, _GDNPrecopyContext) or not use_gdn_deferred_flush(self.vllm_config):
            return ensure(self, kv_cache_config, mamba_group_ids, block_tables)
        _bind_descriptors(self, kv_cache_config)
        ctx = ensure(self, kv_cache_config, mamba_group_ids, block_tables)
        # Ascend saves this object for a delayed bulk copy after Mooncake loads.
        self._mamba_ctx = _bind_precopy(self, ctx, kv_cache_config)
        return self._mamba_ctx

    cls.initialize_kv_cache = initialize
    cls._ensure_align_ctx = ensure_context
