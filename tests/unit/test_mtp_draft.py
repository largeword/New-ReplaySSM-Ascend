"""Exercise the A3 MTP worker's config reconstruction with CPU vLLM."""

import ast
import json
import sys
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from replayssm_ascend.config import load_config
from replayssm_ascend.integration.model import use_gdn_deferred_flush
from replayssm_ascend.serve import service_plan
from tests.unit.test_release import ASCEND_SOURCE, load_ascend_config


def _draft_builder(ascend):
    """Run the decorated upstream method without importing the rest of the NPU worker."""
    from vllm.config import VllmConfig, replace

    path = ASCEND_SOURCE / "worker/v2/spec_decode/target_dependent_ar/speculator.py"
    method = next(
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "_create_draft_vllm_config"
    )
    namespace = dict(
        draft_config_context=ascend.draft_config_context,
        VllmConfig=VllmConfig,
        replace=replace,
        model_supports_dcp=lambda _: False,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


@pytest.mark.parametrize("role", ["fused", "prefill", "decode"])
def test_candidate_mtp_draft_config(monkeypatch, tmp_path, role):
    from vllm.config import CacheConfig, ModelConfig, SpeculativeConfig, VllmConfig

    ascend = load_ascend_config(monkeypatch, tmp_path)
    plan = service_plan(load_config(role=role), None, role, {})
    argv = plan["vllm_argv"]
    extra = json.loads(argv[argv.index("--additional-config") + 1]) if "--additional-config" in argv else {}
    monkeypatch.setenv("REPLAYSSM_VARIANT", plan["env"]["REPLAYSSM_VARIANT"])
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.platform", NS(apply_ascend_breakable_cudagraph_allowlist=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", NS(model_uses_kimi_kda=lambda _: False))
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen_gdn_recoverssm", None)
    del sys.modules["vllm_ascend.models.qwen_gdn_recoverssm"]
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.observability.runtime_config",
        NS(
            ADDITIONAL_CONFIG_STRIP_KEYS=(),
            build_runtime_config_from_additional=lambda _: NS(path=None, hot_reload=False, runtime_config=None),
        ),
    )
    monkeypatch.setattr(ascend.AscendConfig, "derive_and_validate", lambda *_: None)

    # Avoid loading weights and setting up a device. Retain both Pydantic validators.
    monkeypatch.setattr(ModelConfig, "__post_init__", lambda *_: None)
    monkeypatch.setattr(SpeculativeConfig, "__post_init__", lambda *_: None)
    monkeypatch.setattr(VllmConfig, "__post_init__", lambda *_: None)
    model = ModelConfig(tokenizer="stub", max_model_len=133120)
    model._architecture = "Qwen3_5ForConditionalGeneration"
    model._model_info = NS(supports_replayssm=True)
    model.hf_text_config = NS(model_type="qwen3_5_text")
    target = VllmConfig(
        model_config=model,
        cache_config=CacheConfig(use_replayssm="--use-replayssm" in argv),
        speculative_config=SpeculativeConfig(
            method="mtp", num_speculative_tokens=plan["config"]["speculative_config"]["num_speculative_tokens"]
        ),
        additional_config=extra,
    )
    worker = NS(vllm_config=target, draft_model_config=NS(is_moe=False))
    create = _draft_builder(ascend)

    def validate(config):
        assert ascend.is_draft_config_context()
        ascend.init_ascend_config(config)
        assert use_gdn_deferred_flush(config)

    monkeypatch.setattr(VllmConfig, "__post_init__", validate)
    with monkeypatch.context() as previous:
        previous.setattr(target, "additional_config", plan["config"]["additional_config"])
        with pytest.raises(ValidationError, match="replayssm_config") as exc:
            create(worker)
        assert exc.value.errors()[0]["type"] == "unexpected_keyword_argument"
    draft = create(worker)
    assert draft.model_config is worker.draft_model_config
    assert use_gdn_deferred_flush(target)
    assert not use_gdn_deferred_flush(draft)
