"""Exercise bindings with CPU tensors and vLLM 0.34's actual state descriptors."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from replayssm_ascend import plugin
from replayssm_ascend.distributed.mooncake import check_layout, install_transfer
from replayssm_ascend.integration import model
from replayssm_ascend.worker import precopy


def config(heads=48, d=7):
    return NS(
        cache_config=NS(use_replayssm=True, mamba_ssm_cache_dtype="float32"),
        parallel_config=NS(tensor_parallel_size=4),
        model_config=NS(
            hf_text_config=NS(
                linear_num_key_heads=16,
                linear_num_value_heads=heads,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
            )
        ),
        speculative_config=NS(num_speculative_tokens=d),
        kv_transfer_config=None,
    )


def test_opt_in_registration(monkeypatch, tmp_path):
    monkeypatch.setattr(plugin, "_active", None)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delenv("_REPLAYSSM_ASCEND_LAUNCH", raising=False)
    monkeypatch.delenv("REPLAYSSM_VARIANT", raising=False)
    preflight = Mock(return_value=tmp_path)
    monkeypatch.setattr(plugin, "_preflight", preflight)
    plugin.register()
    preflight.assert_not_called()
    monkeypatch.setenv("REPLAYSSM_VARIANT", "candidate")
    plugin.register()
    assert not model.use_gdn_deferred_flush(config())
    preflight.assert_not_called()
    monkeypatch.setenv("_REPLAYSSM_ASCEND_LAUNCH", "1")
    monkeypatch.setenv("REPLAYSSM_VARIANT", "native")
    plugin.register()
    preflight.assert_not_called()
    assert plugin._active is None
    monkeypatch.setenv("REPLAYSSM_VARIANT", "candidate")
    plugin.register()
    plugin.register()
    preflight.assert_called_once()
    assert isinstance(sys.meta_path[0], plugin._Finder)
    monkeypatch.setenv("REPLAYSSM_VARIANT", "native")
    with pytest.raises(RuntimeError, match="fresh service"):
        plugin.register()


@pytest.mark.parametrize("heads", [32, 48])
@pytest.mark.parametrize("d", [3, 7])
def test_page_aliases_and_rebinding(monkeypatch, heads, d):
    cfg = config(heads, d)
    monkeypatch.setattr(model, "use_gdn_deferred_flush", lambda _: True)
    mod = NS(gdn_mamba_state_shape_from_config=lambda _: ((1,), (2,), (3,)), validate_qwen_gdn_recoverssm=Mock())
    model.install_descriptors(mod)
    layout = model.validate_deferred(cfg)
    shapes = mod.gdn_mamba_state_shape_from_config(cfg)
    assert shapes == ((1,), (2,), layout.storage_shape)
    assert layout.num_key_heads == 4 and layout.num_value_heads == heads // 4
    layer = NS(vllm_config=cfg, use_gdn_recoverssm=True, kv_cache=[None, None, torch.zeros((2, *shapes[2]))])
    model.bind_layer(layer)
    views = model.bound_views(layer)
    assert views is model.bound_views(layer)
    layer.kv_cache[2] = layer.kv_cache[2].clone()
    assert views[0].data_ptr() != model.bound_views(layer)[0].data_ptr()
    cfg.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    with pytest.raises(ValueError, match="FP32"):
        mod.validate_qwen_gdn_recoverssm(cfg)


@pytest.mark.parametrize(
    "kw",
    [
        {"kv_connector": "Other"},
        {"kv_connector": "MooncakeConnectorV2", "kv_connector_module_path": "custom"},
        {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {"use_layerwise": True}},
    ],
)
def test_reject_non_pull(kw):
    cfg = config()
    cfg.kv_transfer_config = NS(**kw)
    with pytest.raises(ValueError, match="Mooncake pull"):
        model.validate_deferred(cfg)


def test_transfer_checks_precede_dma():
    worker = NS(tp_size=4, block_shapes=[[(10, 16), (12, 128, 128), (128,)]], block_lens=[[320, 786432, 512]])
    remote = NS(metadata_by_pcp_rank=[0], block_shapes=[worker.block_shapes[0].copy()], block_lens=worker.block_lens)
    entries = {(0, 0): []}
    recorder = Mock()
    cls = type("Transfer", (), {"_append_mamba_transfer_addresses": recorder})
    install_transfer(NS(MooncakeTransferAddressMixin=cls, MambaAttentionBackendEnum=NS(GDN_ATTN="GDN")))
    args = [worker, NS(mamba_type="GDN"), 0, 0, 4, entries, remote, [], [], []]
    cls._append_mamba_transfer_addresses(*args)
    recorder.assert_called_once_with(*args)
    with pytest.raises(ValueError, match="TP"):
        check_layout(worker, remote, entries, 2)
    remote.block_shapes[0][2] = (2, 64)
    with pytest.raises(ValueError, match="geometry"):
        cls._append_mamba_transfer_addresses(*args)
    assert recorder.call_count == 1


def test_bind_before_allocation_and_preserve_mrv2_ordering(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_copy_spec, get_temporal_copy_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    monkeypatch.setattr(precopy, "use_gdn_deferred_flush", lambda _: True)
    cfg = config()
    layout = model.validate_deferred(cfg)
    kind = MambaAttentionBackendEnum.GDN_ATTN
    default = {kind: (get_conv_copy_spec, get_temporal_copy_spec)}
    spec = MambaSpec(
        block_size=128,
        shapes=((10, 2560), (12, 128, 128), layout.storage_shape),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
        mamba_type=kind,
    )
    pages = [torch.zeros(3, *shape, dtype=dtype) for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)]
    layer = NS(_gdn_replay_layout=layout, kv_cache=pages)
    cfg.compilation_config = NS(static_forward_context={"gdn": layer})
    cache = NS(kv_cache_groups=[NS(layer_names=["gdn"], kv_cache_spec=spec)])

    class Worker:
        _align_mode = True
        _mamba_state_copy_funcs = None
        _mamba_spec = None
        device = "cpu"
        vllm_config = cfg
        cache_config = cfg.cache_config
        max_num_reqs = 3
        model = NS(get_mamba_state_copy_funcs=lambda _: default)
        initialize_kv_cache = MambaHybridModelState.initialize_kv_cache
        _get_mamba_group_info = MambaHybridModelState._get_mamba_group_info

        def _ensure_align_ctx(self, *args):
            return self._mamba_ctx

    precopy.install_worker(NS(AscendMambaHybridModelState=Worker))
    worker = Worker()
    table = torch.zeros((3, 8), dtype=torch.int32)
    worker.initialize_kv_cache(cache, NS(block_tables=[NS(gpu=table)], input_block_tables=[table]))
    ctx = worker._mamba_ctx
    assert len(default[kind]) == 2
    assert len(worker._mamba_state_copy_funcs[kind]) == 3
    assert ctx.is_initialized and ctx.num_states == 3 and ctx.mamba_group_ids == [0]
    assert ctx.state_base_addrs.tolist() == [page.data_ptr() for page in pages]
    assert ctx.state_inner_sizes.tolist() == [2560, 12 * 128 * 128, layout.storage_elements]
    assert ctx._gdn_replay_precopy[0].tolist() == [0, 1, 2]
    assert ctx._gdn_replay_precopy[1] == (7, 12, 4, 129, 128, 8, 1808, 21704, 1792)
    assert ctx.run_fused_precopy.__func__ is precopy._run_precopy
    assert worker._ensure_align_ctx(cache, [0], ()) is ctx


@pytest.mark.parametrize("component", [0, 1, 2])
def test_commit_tables_cannot_outlive_page_binding(monkeypatch, component):
    from replayssm_ascend.attention import recoverssm_gdn
    from replayssm_ascend.integration.hooks import get_context

    monkeypatch.setattr(recoverssm_gdn, "is_conv_state_dim_first", lambda: False)
    cfg = config()
    layout = model.validate_deferred(cfg)
    layer = NS(
        num_k_heads=16,
        tp_size=4,
        _gdn_replay_layout=layout,
        kv_cache=[
            torch.empty(2, 10, 20 * 128, dtype=torch.bfloat16),
            torch.zeros(2, 12, 128, 128),
            torch.zeros(2, layout.storage_elements),
        ],
    )
    cfg.compilation_config = NS(static_forward_context={"gdn": layer})
    cfg.scheduler_config = NS(max_num_seqs=3)
    builder = NS(vllm_config=cfg, _context=None, layer_names=["gdn"], num_spec=7, _ones=torch.ones(8))
    ctx = get_context(builder)
    assert ctx.commit_plan.capacity == 8
    assert get_context(builder) is ctx
    layer.kv_cache[component] = layer.kv_cache[component].clone()
    with pytest.raises(RuntimeError, match="cache rebound"):
        get_context(builder)
