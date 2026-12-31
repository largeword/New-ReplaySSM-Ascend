"""Exercise bindings with CPU tensors and vLLM's actual state descriptors."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch

from replayssm_ascend import plugin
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


@pytest.fixture
def ascend_worker(monkeypatch):
    """Exercise both Mamba constructors without NPU or multimodal setup."""
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    path = (
        Path(__file__).resolve().parents[2] / "reference/vllm-ascend/vllm_ascend/worker/v2/model_states/mamba_hybrid.py"
    )

    class AscendModelState(DefaultModelState):
        __init__ = ModelState.__init__
        finish_execution = Mock()

    stubs = {
        "ascend_config": NS(get_ascend_config=lambda: NS(xlite_graph_config=NS(enabled=False))),
        "attention.gdn_attn_builder": NS(AscendGDNAttentionMetadataBuilder=object),
        "utils": NS(model_uses_kimi_kda=None, model_uses_kpool_indexer=None),
        "worker.v2.attn_utils": NS(build_attn_metadata=None),
        "worker.v2.input_batch": NS(AscendInputBatch=object),
        "worker.v2.kv_connector": NS(needs_mamba_state_copy_after_load=lambda _: True),
        "worker.v2.model_states.default": NS(AscendModelState=AscendModelState),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, "vllm_ascend." + name, stub)
    spec = importlib.util.spec_from_file_location("_ascend_mamba_worker", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    precopy.install_worker(module)
    return module


@pytest.mark.parametrize("mode", ["eager", "lazy", "native", "no-prefix"])
def test_bind_before_allocation_and_preserve_mrv2_ordering(monkeypatch, ascend_worker, mode):
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_copy_spec, get_temporal_copy_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

    monkeypatch.setattr(precopy, "use_gdn_deferred_flush", lambda _: mode != "native")
    cfg = config()
    cfg.scheduler_config = NS(max_num_seqs=3, max_num_batched_tokens=16)
    cfg.model_config.get_inputs_embeds_size = lambda: 128
    cfg.model_config.dtype = torch.bfloat16
    cfg.cache_config.enable_prefix_caching = mode != "no-prefix"
    cfg.cache_config.use_kda_recoverssm = True
    cfg.use_replayssm_trackers = False
    cfg.num_spec_tokens_for_verification = 7
    layout = model.validate_deferred(cfg)
    kind = MambaAttentionBackendEnum.GDN_ATTN
    default = {kind: (get_conv_copy_spec, get_temporal_copy_spec)}
    spec = MambaSpec(
        block_size=128,
        shapes=((10, 2560), (12, 128, 128), layout.storage_shape),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
        mamba_type=kind,
    )
    pages = spec.split_states(torch.zeros((3, 1, 1, spec.page_size_bytes), dtype=torch.int8))
    layer = NS(_gdn_replay_layout=layout, kv_cache=pages)
    cfg.compilation_config = NS(static_forward_context={"gdn": layer})
    manager = MambaManager.config(enable_prefix_caching=cfg.cache_config.enable_prefix_caching)
    cache = KVCacheConfig(3, [], [KVCacheGroup({"gdn": spec}, manager, spec.block_size)])
    worker = ascend_worker.AscendMambaHybridModelState(
        cfg, NS(get_mamba_state_copy_funcs=lambda _: default), None, torch.device("cpu")
    )
    table = torch.zeros((3, 8), dtype=torch.int32)
    if mode == "lazy":
        ctx = worker._ensure_align_ctx(cache, [0], (table,))
    else:
        worker.initialize_kv_cache(cache, NS(block_tables=[NS(gpu=table)], input_block_tables=[table]))
        if mode == "no-prefix":
            assert not hasattr(worker, "_mamba_ctx")
            return
        ctx = worker._mamba_ctx
    assert len(default[kind]) == 2
    if mode == "native":
        assert type(ctx) is MambaSpecDecodeGPUContext
        assert ctx.num_states == 2
        return
    assert len(worker._mamba_state_copy_funcs[kind]) == 3
    assert ctx.is_initialized and ctx.num_states == 3 and ctx.mamba_group_ids == [0]
    assert ctx.state_base_addrs.tolist() == [page.data_ptr() for page in pages]
    assert ctx.state_inner_sizes.tolist() == [2560, 12 * 128 * 128, layout.storage_elements]
    assert ctx.state_kinds.tolist() == [0, 1, 2]
    assert ctx.geometry == (7, 12, 4, 129, 128, 8, 1808, 21704, 1792)
    assert worker._ensure_align_ctx(cache, [0], ()) is ctx is worker._mamba_ctx

    # Bulk transfer must finish before pre-copy. A failed step discards its copy.
    ascend_worker.has_kv_transfer_group = lambda: True
    ascend_worker.get_kv_transfer_group = lambda: NS()
    ascend_worker.preprocess_mamba_align_fused_kernel = MagicMock()
    kernel = MagicMock()
    monkeypatch.setattr(precopy, "precopy_mamba_align_fused_kernel", kernel)
    launch = kernel.__getitem__.return_value
    batch = NS(num_reqs=2, idx_mapping=torch.arange(2), query_start_loc=torch.arange(3))
    worker.preprocess_state(batch, (table,), cache, torch.zeros(2))
    launch.assert_not_called()
    worker.copy_state_after_kv_load()
    launch.assert_called_once()
    assert launch.call_args.kwargs["gdn_state_kind_ptr"] is ctx.state_kinds
    worker.preprocess_state(batch, (table,), cache, torch.zeros(2))
    worker.finish_execution(failed=True)
    worker.copy_state_after_kv_load()
    launch.assert_called_once()

    # The fused service has no connector and copies in preprocess_state itself.
    ascend_worker.has_kv_transfer_group = lambda: False
    launch.reset_mock()
    worker.preprocess_state(batch, (table,), cache, torch.zeros(2))
    launch.assert_called_once()
    assert launch.call_args.kwargs["gdn_state_kind_ptr"] is ctx.state_kinds


@pytest.mark.parametrize("component", [0, 1, 2])
@pytest.mark.parametrize("in_place", [False, True])
def test_commit_tables_cannot_outlive_page_binding(monkeypatch, component, in_place):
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
    replacement = layer.kv_cache[component].clone()
    if in_place:
        layer.kv_cache[component].set_(replacement)
    else:
        layer.kv_cache[component] = replacement
    with pytest.raises(RuntimeError, match="cache rebound"):
        get_context(builder)
