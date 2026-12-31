"""Aligned MRv2 pre-copy moves the live prefix with its recurrent checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba import mamba_utils as model_mamba
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.worker import mamba_utils

from replayssm_ascend.layout import GDNReplayLayout
from replayssm_ascend.worker.precopy import _bind_descriptors, _bind_precopy


def _copy_context(views, layout, table):
    """Bind real MRv2 cache descriptors and the plugin's pre-copy entry point."""
    gdn = MambaAttentionBackendEnum.GDN_ATTN
    spec = MambaSpec(
        block_size=16,
        shapes=tuple(tuple(tensor.shape[1:]) for tensor in views),
        dtypes=tuple(tensor.dtype for tensor in views),
        mamba_type=gdn,
    )
    group = KVCacheGroup({"gdn": spec}, MambaManager.config(enable_prefix_caching=True), spec.block_size)
    config = KVCacheConfig(num_blocks=views[0].shape[0], kv_cache_tensors=[], kv_cache_groups=[group])
    layers = {"gdn": SimpleNamespace(kv_cache=views, _gdn_replay_layout=layout)}
    funcs = {gdn: (model_mamba.get_conv_copy_spec, model_mamba.get_temporal_copy_spec)}
    state = SimpleNamespace(
        model=SimpleNamespace(get_mamba_state_copy_funcs=lambda types: funcs),
        _mamba_state_copy_funcs=None,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers)),
    )
    _bind_descriptors(state, config)
    assert len(funcs[gdn]) == 2
    ctx = mamba_utils.MambaSpecDecodeGPUContext.create(4, config, state._mamba_state_copy_funcs, layers, state.device)
    ctx.initialize_from_forward_context(config, layers, state._mamba_state_copy_funcs, [table])
    ctx = _bind_precopy(state, ctx, config)
    assert ctx.num_states == 3
    return ctx


@pytest.mark.parametrize("channel_first", [False, True])
@pytest.mark.parametrize("depth", [3, 7])
def test_precopy_uses_source_page_without_bias_for_replay_and_checkpoint(channel_first, depth, monkeypatch):
    for module in (model_mamba, mamba_utils):
        monkeypatch.setattr(module, "is_conv_state_dim_first", lambda: channel_first)
    layout = GDNReplayLayout(6, depth, 47, 33, 2)
    raw = torch.randint(-(2**31), 2**31 - 1, (7, layout.storage_elements + 32), dtype=torch.int32)
    replay = raw[:, 16:-16].view(torch.float32)
    pending, records, keys = layout.unpack(replay)
    conv = torch.randn(7, 10, 11, dtype=torch.bfloat16)
    if channel_first:
        conv = conv.transpose(1, 2).contiguous()
    state = torch.randn(7, 6, 47, 33)
    views = (conv, state, replay)
    table = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)

    def ints(*values):
        return torch.tensor(values, dtype=torch.int32)

    ctx = _copy_context(views, layout, table)
    for counts in ((0, 1, depth - 1), (depth - 1, 0, 1)):
        pending[1::2] = ints(*counts)
        expected_raw = raw.clone()
        expected_pending, expected_records, expected_keys = layout.unpack(expected_raw[:, 16:-16].view(torch.float32))
        expected_state = state.clone()
        expected_conv = conv.clone()
        for (source, target), count in zip(table.tolist(), counts):
            expected_pending[target] = count
            expected_records[target, :, :count] = records[source, :, :count]
            expected_keys[target, :, :count] = keys[source, :, :count]
            expected_state[target] = state[source]
            # Only convolution advances by one for the accepted step.
            if channel_first:
                expected_conv[target, :, :-1] = conv[source, :, 1:]
            else:
                expected_conv[target, :-1] = conv[source, 1:]

        ctx.run_fused_precopy(4, ints(1, 1, 1), ints(0, 0, 0), ints(1, 1, 1), ints(2, -1, 0, 1))
        assert torch.equal(raw, expected_raw)
        assert torch.equal(state, expected_state)
        assert torch.equal(conv, expected_conv)
