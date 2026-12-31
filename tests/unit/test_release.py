"""Exercise runtime compatibility against Ascend sources without an NPU runtime."""

import ast
import importlib
import inspect
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from replayssm_ascend import plugin
from replayssm_ascend._revision import git_commit
from replayssm_ascend.integration.model import validate_deferred

ASCEND_SOURCE = Path(__file__).resolve().parents[2] / "reference/vllm-ascend/vllm_ascend"


def test_cpu_baseline_matches_a3_image():
    """Only the development environment is locked to the checked-out A3 image."""
    from vllm._version import __commit_id__

    dockerfile = (ASCEND_SOURCE.parent / "Dockerfile.a3").read_text()
    tag = re.search(r"^ARG VLLM_TAG=v(\S+)$", dockerfile, re.M)[1]
    commit = re.search(r"^ARG VLLM_COMMIT=(.*)$", dockerfile, re.M)[1].strip('"')
    source = git_commit(ASCEND_SOURCE.parents[1] / "vllm")
    assert source != "unknown" and __commit_id__ and source.startswith(__commit_id__.removeprefix("g"))
    if commit:
        assert source.startswith(commit)
    else:
        assert metadata.version("vllm") == tag + "+cpu"


def release_tree(dest):
    if not ASCEND_SOURCE.is_dir():
        pytest.fail("Initialize the reference/vllm-ascend submodule for source compatibility tests")
    root = dest / "vllm_ascend"
    targets = (name.removeprefix("vllm_ascend.").replace(".", "/") + ".py" for name in plugin._HOOKS)
    for rel in (
        *targets,
        "attention/gdn.py",
        "attention/tree_attention/common_tree.py",
        "models/qwen4_exp/recoverssm_config.py",
        "config_utils.py",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ASCEND_SOURCE / rel, path)
    (root / "__init__.py").touch()
    return root


def test_reference_gdn_exports(tmp_path):
    root = release_tree(tmp_path)
    plugin.verify_release(root)
    pinned = ast.parse((root / "attention/gdn.py").read_text())
    names = {n.name for n in pinned.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names.update(a.asname or a.name for n in pinned.body if isinstance(n, ast.ImportFrom) for a in n.names)
    local = ast.parse((Path(plugin.__file__).parent / "attention/gdn.py").read_text())
    for node in local.body:
        if isinstance(node, ast.ImportFrom) and node.module == "vllm_ascend.attention.gdn":
            assert {a.name for a in node.names} <= names


def _declaration(path, *names):
    """Read the real Python signature without loading any NPU libraries or function bodies."""
    node = ast.parse(path.read_text())
    for name in names:
        node = next(n for n in node.body if getattr(n, "name", None) == name)
    args = node.args
    # Only the presence of a default matters for binding.
    for param in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        param.annotation = None
    args.defaults = [ast.Constant(None) for _ in args.defaults]
    args.kw_defaults = [ast.Constant(None) if default is not None else None for default in args.kw_defaults]
    namespace = {}
    exec(f"def signature({ast.unparse(args)}): pass", namespace)
    return namespace["signature"]


def test_main_gdn_call_signatures():
    """Check upstream call sites, our replacement and the launch-time compatibility checks together."""
    source = ASCEND_SOURCE / "attention/gdn.py"
    cls = "AscendGatedDeltaNetAttention"
    patch = ModuleType("vllm_ascend.patch.worker.patch_qwen3_5")
    patch._GDN_PATCH_TARGET = patch.AscendGatedDeltaNetAttention = NS(
        _forward_core=_declaration(source, cls, "_forward_core"),
        get_state_shape=_declaration(source, cls, "get_state_shape"),
    )
    plugin.verify_module(patch)
    replacement = inspect.signature(_declaration(Path(plugin.__file__).parent / "attention/gdn.py", "_forward_core"))
    calls = [
        n
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_forward_core"
    ]
    assert calls
    for call in calls:
        replacement.bind(None, *([None] * len(call.args)), **dict.fromkeys(k.arg for k in call.keywords))

    gdn = ModuleType("vllm_ascend.attention.gdn")
    checkpoint = ASCEND_SOURCE / "ops/gdn_checkpoint.py"
    gdn.ensure_gdn_checkpoint_workspace = _declaration(checkpoint, "ensure_gdn_checkpoint_workspace")
    gdn.run_gdn_checkpoint_prefill = _declaration(checkpoint, "run_gdn_checkpoint_prefill")
    gdn.gdn_layer_norm_scatter_npu = _declaration(
        ASCEND_SOURCE / "ops/triton/qwen4_exp/gdn_layer_norm_scatter.py", "gdn_layer_norm_scatter_npu"
    )
    gdn.DeviceOperator = NS(
        fused_gdn_gating=_declaration(ASCEND_SOURCE / "device/device_op.py", "BaseDeviceAdaptor", "fused_gdn_gating")
    )
    plugin.verify_module(gdn)


def test_only_split_requires_mooncake(monkeypatch, tmp_path):
    root = release_tree(tmp_path)
    plugin._module_path(root, plugin._MOONCAKE).unlink()
    monkeypatch.setenv("REPLAYSSM_ROLE", "fused")
    plugin.verify_release(root)
    assert plugin._MOONCAKE not in plugin._Finder(root).hooks
    for role in ("prefill", "decode"):
        monkeypatch.setenv("REPLAYSSM_ROLE", role)
        with pytest.raises(RuntimeError, match="mooncake.base_worker"):
            plugin.verify_release(root)
    (root / "ascend_config.py").unlink()
    with pytest.raises(RuntimeError, match="missing hook target .*ascend_config.py"):
        plugin.verify_release(root)


def setup_release(monkeypatch, tmp_path, name):
    release_tree(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(plugin, "_active", None)
    monkeypatch.setenv("_REPLAYSSM_ASCEND_LAUNCH", "1")
    monkeypatch.setenv("REPLAYSSM_VARIANT", "candidate")
    for key in ["vllm_ascend", name.rpartition(".")[0], name]:
        monkeypatch.setitem(sys.modules, key, None)
        del sys.modules[key]


@pytest.mark.parametrize("changed", [False, True])
def test_release_ascend_config_keeps_strict_validation(monkeypatch, tmp_path, changed):
    """The real Ascend dataclass rejects extension keys without the launch hook."""
    from pydantic import ValidationError

    name = "vllm_ascend.ascend_config"
    setup_release(monkeypatch, tmp_path, name)
    if changed:
        path = tmp_path / "vllm_ascend/ascend_config.py"
        with path.open("a") as file:
            file.write("\n# Local build\nEXTRA_CONFIG = True\n")
    hw = NS(
        DeviceAdaptorFamily=NS(FP8_OPTIMIZED=1),
        HardwareCapability=NS(NPUGRAPH_EX=0),
        get_current_hardware_profile=lambda: NS(supports=lambda _: True, device_adaptor_family=0),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.device.hardware_profile", hw)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.device.device_config",
        NS(is_950=lambda: False, get_ascend_device_type=lambda: NS(name="A3")),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.logger", NS(_LOG_MAX_BYTES=1024, _LOG_MAX_COUNT=1))
    monkeypatch.setitem(sys.modules, "vllm_ascend.kv_trace.kv_trace_config", NS(KVTraceConfig=dict))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.distributed.expert_transfer.expert_offload_config",
        NS(validate_expert_offload_config=None),
    )
    cls = importlib.import_module(name).AscendConfig
    settings = {"sparse_kv_offload_config": None, "replayssm_config": {"defer_flush": True}}
    with pytest.raises(ValidationError, match="replayssm_config"):
        cls(**settings)
    plugin.register()
    assert cls(**settings, enable_cpu_binding=False).enable_cpu_binding is False
    with pytest.raises(ValidationError, match="unrelated_key"):
        cls(**settings, unrelated_key=True)
    with pytest.raises(ValueError, match="conflicts"):
        cls(sparse_kv_offload_config=None, replayssm_config={"defer_flush": False})


@pytest.mark.parametrize(
    "module,source,missing",
    [
        ("ascend_config", "class RenamedConfig: pass", "AscendConfig"),
        ("models.qwen_gdn_recoverssm", "def _uses_gdn_recoverssm(config, required): pass", "required"),
        ("models.qwen_gdn_recoverssm", "def _uses_gdn_recoverssm(config): pass", "gdn_mamba_state_shape_from_config"),
    ],
)
def test_report_incompatible_interface_on_import(monkeypatch, tmp_path, module, source, missing):
    name = f"vllm_ascend.{module}"
    setup_release(monkeypatch, tmp_path, name)
    plugin._module_path(tmp_path / "vllm_ascend", name).write_text(source)
    plugin.register()
    with pytest.raises(RuntimeError, match=f"Incompatible Ascend module {name}.*{missing}"):
        importlib.import_module(name)


def test_optional_parameters_and_inherited_methods_are_compatible():
    class Base:
        def initialize_kv_cache(self, config, tables, *, extra=False):
            pass

    class Worker(Base):
        def _ensure_align_ctx(self, config, groups, tables):
            pass

    mod = ModuleType("vllm_ascend.worker.v2.model_states.mamba_hybrid")
    mod.AscendMambaHybridModelState = Worker
    plugin.verify_module(mod)


def test_gdn_requires_checkpoint_and_normalization_interfaces():
    gdn = ModuleType("vllm_ascend.attention.gdn")
    gdn.ensure_gdn_checkpoint_workspace = lambda layer, qkv: None
    gdn.run_gdn_checkpoint_prefill = lambda *args: None
    gdn.DeviceOperator = NS(fused_gdn_gating=lambda *args, output_raw_beta=False: None)
    with pytest.raises(RuntimeError, match="attention.gdn.*gdn_layer_norm_scatter_npu"):
        plugin.verify_module(gdn)
    gdn.gdn_layer_norm_scatter_npu = lambda *args, activation, out: None
    with pytest.raises(RuntimeError, match="restore_idx"):
        plugin.verify_module(gdn)
    gdn.gdn_layer_norm_scatter_npu = lambda *args, activation, out, restore_idx: None
    plugin.verify_module(gdn)
    gdn.run_gdn_checkpoint_prefill = lambda layer, metadata: None
    with pytest.raises(RuntimeError, match="run_gdn_checkpoint_prefill.*9 positional arguments"):
        plugin.verify_module(gdn)


@pytest.mark.parametrize("already_imported", [True, False])
def test_release_config_hooks(monkeypatch, tmp_path, already_imported):
    """Load the real Ascend model descriptor and vLLM calculators, stubbing only hardware."""
    name = "vllm_ascend.models.qwen_gdn_recoverssm"
    setup_release(monkeypatch, tmp_path, name)
    hw = ModuleType("vllm_ascend.device.hardware_profile")
    hw.HardwareCapability = NS(GDN_COMPATIBILITY=0)
    hw.get_current_hardware_profile = lambda: NS(supports=lambda _: False)
    monkeypatch.setitem(sys.modules, hw.__name__, hw)
    if already_imported:
        importlib.import_module(name)
    plugin.register()
    mod = importlib.import_module(name)
    for model, heads, tp in [("qwen3_5_moe_text", 32, 4), ("qwen3_5_text", 48, 4), ("qwen3_5_text", 48, 2)]:
        cfg = NS(
            additional_config={"replayssm_config": {"defer_flush": True}},
            parallel_config=NS(
                tensor_parallel_size=tp,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            cache_config=NS(
                use_replayssm=True,
                mamba_ssm_cache_dtype="float32",
                mamba_cache_dtype="bfloat16",
                enable_prefix_caching=True,
            ),
            model_config=NS(
                dtype=torch.bfloat16,
                hf_text_config=NS(
                    model_type=model,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                    linear_num_key_heads=16,
                    linear_num_value_heads=heads,
                    linear_conv_kernel_dim=4,
                ),
            ),
            speculative_config=NS(num_speculative_tokens=7),
            kv_transfer_config=None,
            mamba_config=NS(enable_stochastic_rounding=False),
        )
        mod.validate_qwen_gdn_recoverssm(cfg)
        assert mod.gdn_mamba_state_shape_from_config(cfg)[2] == validate_deferred(cfg).storage_shape
        assert mod.gdn_mamba_state_dtype_from_config(cfg) == (torch.bfloat16, torch.float32, torch.float32)
        cfg.additional_config["replayssm_config"]["defer_flush"] = False
        assert mod.gdn_mamba_state_shape_from_config(cfg)[2] == (heads // tp, 8, 257)
        cfg.cache_config.use_replayssm = False
        assert len(mod.gdn_mamba_state_shape_from_config(cfg)) == 2


@pytest.mark.parametrize("align", [False, True])
def test_release_commit_uses_real_spec_tokens(monkeypatch, tmp_path, align):
    """Use pinned metadata and the project commit context up to kernel launch."""
    from replayssm_ascend.attention import recoverssm_gdn as runtime
    from replayssm_ascend.layout import GDNReplayLayout

    name = "vllm_ascend.attention.gdn_recoverssm_metadata"
    setup_release(monkeypatch, tmp_path, name)
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.recoverssm_gdn", runtime)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.utils", NS(get_mamba_cache_mode=lambda _: "align" if align else "none")
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.gdn_attn_builder",
        NS(AscendGDNAttentionBackend=object, AscendGDNAttentionMetadataBuilder=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.recoverssm_metadata",
        NS(recoverssm_request_indices=None, recoverssm_spec_rows=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.glm5next.recoverssm_metadata",
        NS(AscendKDARecoverSSMMetadataBuilder=NS(_normalize_graph_padding=None)),
    )
    plugin.register()
    mod = importlib.import_module(name)
    planner = Mock()
    monkeypatch.setattr(runtime, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(runtime, "prepare_commit_plan", planner)
    monkeypatch.setattr(runtime, "compact_conv_state", Mock())
    monkeypatch.setattr(runtime, "gdn_recoverssm_commit", Mock())
    layout = GDNReplayLayout(12, 7, 128, 128, 4)
    layer = NS(
        num_k_heads=16,
        tp_size=4,
        _gdn_replay_layout=layout,
        kv_cache=[
            torch.empty(3, 10, 2560, dtype=torch.bfloat16),
            torch.empty(3, 12, 128, 128),
            torch.zeros(3, layout.storage_elements),
        ],
    )
    context = runtime.GDNRecoverSSMCommitContext.create([layer], spec_query_len=8, max_num_reqs=2)
    # Only one token was verified. The corrupt end offset of 2 fits the
    # window, the total mixed batch and the padded graph, but exceeds verify.
    commit = mod.AscendGDNRecoverSSMCommitMetadata(
        state_indices=torch.tensor([[1], [0]]),
        query_start_loc=torch.tensor([0, 2, 8]),
        request_indices=torch.tensor([1]),
        block_table=torch.tensor([[1, 2], [1, 2]]) if align else None,
        num_computed_tokens=torch.tensor([0, 127]) if align else None,
        block_size=128 if align else None,
    )
    meta = mod.AscendGDNRecoverSSMMetadata(
        num_prefills=1,
        num_prefill_tokens=3,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=1,
        num_actual_tokens=4,
        recoverssm_commit=commit,
        recoverssm_context=context,
    )
    accepted = torch.tensor([0, 1])
    post = meta.commit_recoverssm_state(accepted)
    planner.assert_called_once()
    assert planner.call_args.args[1].tolist() == [1]
    assert planner.call_args.args[2].tolist() == [0, 2]
    assert planner.call_args.kwargs["request_indices"] is commit.request_indices
    assert planner.call_args.kwargs["num_tokens"] == 1
    if align:
        assert post.num_spec_decodes == 1 and post.block_size == 128
        assert post.block_table is commit.block_table
        assert post.num_computed_tokens is commit.num_computed_tokens
        assert post.request_indices is commit.request_indices
    else:
        assert post is None
    meta.recoverssm_commit = None
    assert meta.commit_recoverssm_state(accepted) is None
    planner.assert_called_once()
