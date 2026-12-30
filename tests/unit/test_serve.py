import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from replayssm_ascend import serve
from replayssm_ascend.config import DEFAULT_CONFIG, ROLES, VARIANTS, load_config, serve_argv


def test_default_and_alternate_model_plans(capsys):
    assert load_config() == load_config(DEFAULT_CONFIG.with_name("qwen38_27b.json"))
    assert serve.main(["--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["variant"], plan["role"]) == ("candidate", "fused")
    assert plan["vllm_argv"][:2] == ["serve", "Qwen/Qwen3.8-27B"]
    assert "--kv-transfer-config" not in plan["vllm_argv"]
    assert "--additional-config" not in plan["vllm_argv"]
    assert plan["config"]["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 7}
    assert plan["config"]["compilation_config"] == {"cudagraph_mode": "FULL_DECODE_ONLY"}
    assert plan["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert plan["env"]["REPLAYSSM_VARIANT"] == "candidate"
    alternate = load_config(DEFAULT_CONFIG.with_name("qwen36_35b_a3b.json"))
    assert alternate["model"] == "Qwen/Qwen3.6-35B-A3B"
    assert alternate["served_model_name"] == "qwen3.6"


def test_plan_requires_no_torch_vllm_or_site_packages():
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "replayssm_ascend.serve",
            "--plan",
            "--model",
            "/weights/Qwen 27B",
            "--mtp",
            "3",
            "--eager",
            "--variant",
            "immediate",
        ],
        cwd=DEFAULT_CONFIG.parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["vllm_argv"][:2] == ["serve", "/weights/Qwen 27B"]
    assert plan["env"]["REPLAYSSM_VARIANT"] == "immediate"
    assert plan["config"]["speculative_config"]["num_speculative_tokens"] == 3
    assert "--enforce-eager" in plan["vllm_argv"]
    assert "--compilation-config" not in plan["vllm_argv"]


def test_native_and_replay_placement_and_cache_isolation():
    config = load_config()
    base = {"VLLM_PLUGINS": "other,ascend,replayssm_ascend", "SECRET": "hidden", "VLLM_CACHE_ROOT": "/cache"}
    plans = [serve.service_plan(config, variant, "fused", base) for variant in VARIANTS]
    for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
        assert len({plan["env"][key] for plan in plans}) == 3
    for plan in plans:
        enabled = plan["variant"] != "native"
        plugins = plan["env"]["VLLM_PLUGINS"].split(",")
        assert len(plugins) == len(set(plugins))
        assert {"other", "ascend", "ascend_kv_connector", "ascend_model"} <= set(plugins)
        assert ("replayssm_ascend" in plugins) == enabled
        assert ("--use-replayssm" in plan["vllm_argv"]) == enabled
        assert ("REPLAYSSM_VARIANT" in plan["env"]) == enabled
        assert "_REPLAYSSM_ASCEND_LAUNCH" not in plan["env"]
        assert "SECRET" not in plan["env"]
        assert plan["env"]["VLLM_CACHE_ROOT"].startswith("/cache/replayssm/")
    assert plans[1]["vllm_argv"] == plans[2]["vllm_argv"]
    assert plans[2] == serve.service_plan(config, "candidate", "fused", base)
    mtp3 = serve.service_plan(load_config(mtp=3), "candidate", "fused", base)
    assert plans[2]["env"]["VLLM_CACHE_ROOT"] != mtp3["env"]["VLLM_CACHE_ROOT"]


def test_split_matches_cache_and_window_across_roles():
    producer, consumer = (load_config(role=role) for role in ("prefill", "decode"))
    assert (producer.pop("port"), consumer.pop("port")) == (8990, 8991)
    assert set(producer.pop("devices")).isdisjoint(consumer.pop("devices"))
    for config, kv_role, kv_port in ((producer, "kv_producer", 36000), (consumer, "kv_consumer", 37000)):
        assert config.pop("kv_transfer_config") == {
            "kv_connector": "MooncakeConnectorV2",
            "kv_connector_extra_config": {"use_layerwise": False},
            "kv_role": kv_role,
            "kv_port": kv_port,
        }
    assert producer == consumer


@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        ("dtype", "float16", "bfloat16"),
        ("mamba_cache_dtype", "float32", "convolution"),
        ("mamba_ssm_cache_dtype", "bfloat16", "float32"),
        ("enable_prefix_caching", False, "mamba_cache_mode"),
        ("enable_prefix_caching", "false", "boolean"),
        ("tensor_parallel_size", 2, "devices"),
        ("devices", [0, 0, 1, 2], "devices"),
        ("data_parallel_size", False, "data_parallel_size"),
        ("speculative_config.num_speculative_tokens", 0, "num_speculative_tokens"),
        ("speculative_config.method", "dflash", "mtp"),
        ("max_num_batched_tokens", 1, "max_num_batched_tokens"),
        ("compilation_config.cache_dir", "/tmp/shared", "unknown"),
        ("mooncake.decode.devices", [3, 4, 5, 6], "disjoint"),
        ("mooncake.decode.kv_port", 36004, "conflicting"),
        ("mooncake.prefill.kv_port", 65535, "kv_port"),
        ("mooncake.prefill.port", 8991, "conflicting"),
        ("mooncake.kv_connector_extra_config.use_layerwise", True, "pull"),
        ("mooncake.prefill.tensor_parallel_size", 2, "unknown"),
    ],
)
def test_invalid_target(tmp_path, setting, value, error):
    target = json.loads(DEFAULT_CONFIG.read_text())
    item = target
    *parents, field = setting.split(".")
    for key in parents:
        item = item[key]
    item[field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(target))
    with pytest.raises(ValueError, match=error):
        load_config(path, role="prefill" if setting.startswith("mooncake.") else "fused")


@pytest.mark.parametrize("variant", VARIANTS)
def test_foreground_registration_and_exit_status(monkeypatch, variant):
    plan = serve.service_plan(load_config(), variant, "fused", {})
    events = []
    monkeypatch.setattr(serve, "_preflight", lambda name: events.append(name))
    monkeypatch.setattr(sys, "argv", ["initial"])
    monkeypatch.setitem(sys.modules, "replayssm_ascend.plugin", SimpleNamespace(register=lambda: events.append("hook")))
    monkeypatch.setitem(
        sys.modules, "vllm.platforms", SimpleNamespace(current_platform=SimpleNamespace(device_type="npu"))
    )

    def cli():
        events.append("launch")
        assert os.environ.get("REPLAYSSM_VARIANT") == plan["env"].get("REPLAYSSM_VARIANT")
        assert os.environ.get("_REPLAYSSM_ASCEND_LAUNCH") == ("1" if variant != "native" else None)
        assert sys.argv == ["vllm", *plan["vllm_argv"]]
        return 12

    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", SimpleNamespace(main=cli))
    with patch.dict(os.environ, REPLAYSSM_VARIANT="candidate", _REPLAYSSM_ASCEND_LAUNCH="1"):
        assert serve.run_service(plan) == 12
        assert "_REPLAYSSM_ASCEND_LAUNCH" not in os.environ
    assert events == ([variant, "launch"] if variant == "native" else [variant, "hook", "launch"])


def test_cpu_runtime_cannot_silently_start_service(monkeypatch):
    monkeypatch.setattr(serve.importlib.util, "find_spec", lambda _: None)
    with pytest.raises(RuntimeError, match="Ascend runtime missing"):
        serve._preflight("candidate")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("launched", [True, False])
def test_spawn_bootstrap_precedes_worker_imports(variant, launched):
    code = """
import runpy
import sys
from types import SimpleNamespace
sys.modules["replayssm_ascend.plugin"] = SimpleNamespace(register=lambda: print("registered"))
runpy.run_module("replayssm_ascend.serve", run_name="__mp_main__")
assert "vllm" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", code],
        env={**os.environ, "REPLAYSSM_VARIANT": variant, "_REPLAYSSM_ASCEND_LAUNCH": "1" if launched else ""},
        cwd=DEFAULT_CONFIG.parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ("registered" if launched and variant != "native" else "")


def test_real_vllm_serve_parser(tmp_path: Path):
    pytest.importorskip("vllm")
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    alternate = tmp_path / "no-prefix.json"
    settings = json.loads(DEFAULT_CONFIG.read_text())
    settings.update(enable_prefix_caching=False, mamba_cache_mode="none")
    alternate.write_text(json.dumps(settings))
    for role in ROLES:
        for variant in VARIANTS:
            eager = variant == "immediate"
            config = load_config(alternate if eager else DEFAULT_CONFIG, role=role, eager=eager)
            parsed = parser.parse_args(serve_argv(config, variant))
            assert parsed.model_tag == config["model"]
            assert parsed.use_replayssm == (variant != "native")
            assert parsed.enable_prefix_caching == (not eager)
            assert parsed.enforce_eager == eager
            assert parsed.speculative_config == config["speculative_config"]
            assert (parsed.kv_transfer_config is not None) == (role != "fused")
            if role != "fused":
                assert parsed.disable_hybrid_kv_cache_manager is False
