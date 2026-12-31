import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from replayssm_ascend import serve
from replayssm_ascend.config import DEFAULT_CONFIG, DEFAULT_SPLIT_CONFIG, ROLES, VARIANTS, load_config, serve_argv

# Independent deployment baseline, with --use-replayssm omitted.
BARE_SERVE = shlex.split("""
    serve /mnt/share/weight/Qwen3.8-27B
    --api-server-count 1 --served-model-name qwen3.8 --port 1010
    --tensor-parallel-size 2 --data-parallel-size 1 --max-num-seqs 64
    --seed 1024 --enable-prefix-caching --max-model-len 133120
    --async-scheduling --max-num-batched-tokens 2048 --trust-remote-code
    --allowed-local-media-path /
    --speculative_config '{"method":"qwen3_5_mtp","num_speculative_tokens":7}'
    --mm-processor-cache-gb 0 --mm-encoder-tp-mode data
    --distributed-executor-backend mp --no-disable-hybrid-kv-cache-manager
    --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,
        196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --reasoning-parser qwen3 --all2all-backend allgather_reducescatter --gpu-memory-utilization 0.92
""")


@pytest.mark.parametrize(("interpreter", "role"), [("python3", "fused"), ("python", "prefill"), ("custom", "decode")])
def test_launcher_uses_machine_python_without_uv(tmp_path, interpreter, role):
    script = DEFAULT_CONFIG.parents[1] / "scripts/install_serve.sh"
    env = {"PATH": str(tmp_path)}
    if interpreter == "custom":
        python = tmp_path / "Ascend Python"
        env["REPLAYSSM_PYTHON"] = str(python)
    else:
        python = tmp_path / interpreter
    python.symlink_to(sys.executable)
    result = subprocess.run(
        ["/bin/bash", script, "--role", role, "--plan", "--model", "/weights/Qwen 27B"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    assert plan["role"] == role
    assert plan["vllm_argv"][:2] == ["serve", "/weights/Qwen 27B"]


def test_launcher_does_not_replace_missing_explicit_python(tmp_path):
    script = DEFAULT_CONFIG.parents[1] / "scripts/install_serve.sh"
    (tmp_path / "python3").symlink_to(sys.executable)
    result = subprocess.run(
        ["/bin/bash", script, "--plan"],
        env={"PATH": str(tmp_path), "REPLAYSSM_PYTHON": str(tmp_path / "missing-python")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 127
    assert "missing-python" in result.stderr


def test_default_and_alternate_model_plans(capsys):
    assert {"mooncake", "proxy", "env"}.isdisjoint(json.loads(DEFAULT_CONFIG.read_text()))
    assert load_config() == load_config(DEFAULT_CONFIG.with_name("qwen38_27b.json"))
    assert serve.main(["--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["variant"], plan["role"]) == ("candidate", "fused")
    assert plan["config"]["use_replayssm"] is True
    assert plan["vllm_argv"][:2] == ["serve", "/mnt/share/weight/Qwen3.8-27B"]
    assert "--use-replayssm" in plan["vllm_argv"]
    assert plan["vllm_argv"].count("--no-disable-hybrid-kv-cache-manager") == 1
    assert "--kv-transfer-config" not in plan["vllm_argv"]
    argv = plan["vllm_argv"]
    assert json.loads(argv[argv.index("--additional-config") + 1]) == {"replayssm_config": {"defer_flush": True}}
    assert plan["config"]["speculative_config"] == {"method": "qwen3_5_mtp", "num_speculative_tokens": 7}
    assert plan["config"]["compilation_config"] == json.loads(BARE_SERVE[BARE_SERVE.index("--compilation-config") + 1])
    assert plan["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert plan["env"]["REPLAYSSM_VARIANT"] == "candidate"
    alternate = load_config(DEFAULT_CONFIG.with_name("qwen36_35b_a3b.json"))
    assert alternate["model"] == "Qwen/Qwen3.6-35B-A3B"
    assert alternate["served_model_name"] == "qwen3.6"
    assert alternate["speculative_config"]["method"] == "mtp"
    assert "--trust-remote-code" not in serve_argv(alternate, "candidate")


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
            "native",
        ],
        cwd=DEFAULT_CONFIG.parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["vllm_argv"][:2] == ["serve", "/weights/Qwen 27B"]
    assert plan["variant"] == "native"
    assert plan["env"] == {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}
    assert "--use-replayssm" in plan["vllm_argv"]
    assert plan["config"]["speculative_config"]["num_speculative_tokens"] == 3
    assert plan["config"]["speculative_config"]["method"] == "qwen3_5_mtp"
    assert "--enforce-eager" in plan["vllm_argv"]
    assert "--compilation-config" not in plan["vllm_argv"]


def test_native_and_replay_placement_and_cache_isolation():
    config = load_config()
    base = {"VLLM_PLUGINS": "other,ascend,replayssm_ascend", "SECRET": "hidden", "VLLM_CACHE_ROOT": "/cache"}
    assert VARIANTS == ("native", "candidate")
    native, candidate = (serve.service_plan(config, variant, "fused", base) for variant in VARIANTS)
    plain = serve.service_plan(dict(config, use_replayssm=False), "native", "fused", base)
    assert native["env"] == {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}
    assert "additional_config" not in native["config"]
    assert "--additional-config" not in native["vllm_argv"]
    assert "--use-replayssm" not in plain["vllm_argv"]
    assert native["env"] == plain["env"]
    assert native["config"] == dict(plain["config"], use_replayssm=True)
    assert native["vllm_argv"].count("--use-replayssm") == 1
    assert [arg for arg in native["vllm_argv"] if arg != "--use-replayssm"] == plain["vllm_argv"]
    plugins = candidate["env"]["VLLM_PLUGINS"].split(",")
    assert len(plugins) == len(set(plugins))
    assert {"other", "ascend", "ascend_kv_connector", "ascend_model"} <= set(plugins)
    assert "replayssm_ascend" not in plugins
    assert candidate["env"]["REPLAYSSM_VARIANT"] == "candidate"
    assert "_REPLAYSSM_ASCEND_LAUNCH" not in candidate["env"]
    assert "SECRET" not in candidate["env"]
    assert candidate["env"]["VLLM_CACHE_ROOT"].startswith("/cache/replayssm/")
    assert candidate == serve.service_plan(config, "candidate", "fused", base)
    mtp3 = serve.service_plan(load_config(mtp=3), "candidate", "fused", base)
    for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
        assert candidate["env"][key] != mtp3["env"][key]


@pytest.mark.parametrize("extra", [None, {}, {"replayssm_config": {}}, {"replayssm_config": {"defer_flush": False}}])
def test_disabled_or_absent_defer_flush_uses_upstream(tmp_path, extra):
    path = tmp_path / "upstream.json"
    for role in ROLES:
        settings = json.loads((DEFAULT_CONFIG if role == "fused" else DEFAULT_SPLIT_CONFIG).read_text())
        settings["additional_config"].pop("replayssm_config")
        if extra is not None:
            settings["additional_config"].update(extra)
        elif role == "fused":
            del settings["additional_config"]
        path.write_text(json.dumps(settings))
        config = load_config(path, role=role)
        expected = serve.service_plan(load_config(role=role), "native", role, {})
        for variant in (None, *VARIANTS):
            plan = serve.service_plan(config, variant, role, {})
            assert plan == expected
            assert plan["variant"] == "native"
            assert plan["vllm_argv"].count("--use-replayssm") == 1
            assert "replayssm_config" not in plan["config"].get("additional_config", {})
            assert "REPLAYSSM_VARIANT" not in plan["env"]


def test_explicit_defer_flush_overrides_file(tmp_path, capsys):
    settings = json.loads(DEFAULT_CONFIG.read_text())
    del settings["additional_config"]
    path = tmp_path / "upstream.json"
    path.write_text(json.dumps(settings))
    on = ["--additional-config", '{"replayssm_config":{"defer_flush":true}}']
    off = ["--additional-config", '{"replayssm_config":{"defer_flush":false}}']
    assert serve.main(["--config", str(path), "--plan", *on]) == 0
    assert json.loads(capsys.readouterr().out)["variant"] == "candidate"
    for flags in (off, ["--variant", "candidate", *off], ["--variant", "native", *on]):
        assert serve.main(["--plan", *flags]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["variant"] == "native"
        assert "--use-replayssm" in plan["vllm_argv"]
        assert "--additional-config" not in plan["vllm_argv"]


@pytest.mark.parametrize("missing", [True, False])
def test_disabled_or_absent_replayssm_is_native(tmp_path, capsys, missing):
    path = tmp_path / "native.json"
    for role in ("prefill", "decode", "fused"):
        settings = json.loads((DEFAULT_CONFIG if role == "fused" else DEFAULT_SPLIT_CONFIG).read_text())
        if missing:
            del settings["use_replayssm"]
        else:
            settings["use_replayssm"] = False
        path.write_text(json.dumps(settings))
        config = load_config(path, role=role)
        expected = serve.service_plan(dict(load_config(role=role), use_replayssm=False), "native", role, {})
        assert config["use_replayssm"] is False
        assert "replayssm_config" not in config.get("additional_config", {})
        for variant in (None, *VARIANTS):
            assert serve.service_plan(config, variant, role, {}) == expected
            assert serve_argv(config, variant) == expected["vllm_argv"]
    override = '{"replayssm_config":{"defer_flush":true}}'
    assert serve.main(["--config", str(path), "--additional-config", override, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["variant"] == "native"
    assert "--use-replayssm" not in plan["vllm_argv"]
    assert "--additional-config" not in plan["vllm_argv"]
    assert "REPLAYSSM_VARIANT" not in plan["env"]
    assert "VLLM_PLUGINS" not in plan["env"]


def test_replay_flags_preserve_other_ascend_settings(tmp_path):
    settings = json.loads(DEFAULT_CONFIG.read_text())
    settings["use-replayssm"] = settings.pop("use_replayssm")
    settings["additional-config"] = {**settings.pop("additional_config"), "enable_cpu_binding": False}
    path = tmp_path / "other.json"
    path.write_text(json.dumps(settings))
    config = load_config(path)
    assert serve.service_plan(config, None, "fused", {})["variant"] == "candidate"
    for mode in VARIANTS:
        argv = serve_argv(config, mode)
        extra = json.loads(argv[argv.index("--additional-config") + 1])
        assert extra.pop("enable_cpu_binding") is False
        assert ("replayssm_config" in extra) == (mode == "candidate")


def test_split_matches_cache_and_window_across_roles():
    producer, consumer = (load_config(role=role) for role in ("prefill", "decode"))
    assert (producer["port"], consumer["port"]) == (9510, 8900)
    assert producer["devices"] == [0, 1]
    assert consumer["devices"] == [2, 3]
    assert (producer["max_num_seqs"], consumer["max_num_seqs"]) == (64, 32)
    assert producer["allowed_local_media_path"] == "/" and "allowed_local_media_path" not in consumer
    for config, kv_role, kv_port, engine_id in (
        (producer, "kv_producer", 53000, "0"),
        (consumer, "kv_consumer", 58010, "2"),
    ):
        assert config["max_num_batched_tokens"] == 16384
        assert config["speculative_config"] == load_config()["speculative_config"]
        assert config["enable_prefix_caching"] is False and config["mamba_cache_mode"] == "none"
        assert config["kv_transfer_config"] == {
            "kv_connector": "MooncakeConnectorV2",
            "kv_connector_extra_config": {name: {"dp_size": 1, "tp_size": 2} for name in ("prefill", "decode")},
            "kv_buffer_device": "npu",
            "engine_id": engine_id,
            "kv_role": kv_role,
            "kv_port": kv_port,
        }
    for key in (
        "compilation_config",
        "additional_config",
        "tensor_parallel_size",
        "data_parallel_size",
        "use_replayssm",
    ):
        assert producer[key] == consumer[key]


@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        ("dtype", "float16", "bfloat16"),
        ("mamba_cache_dtype", "float32", "convolution"),
        ("mamba_ssm_cache_dtype", "bfloat16", "float32"),
        ("enable_prefix_caching", False, "mamba_cache_mode"),
        ("enable_prefix_caching", "false", "boolean"),
        ("tensor_parallel_size", 4, "devices"),
        ("devices", [0, 0], "devices"),
        ("data_parallel_size", False, "data_parallel_size"),
        ("api_server_count", 0, "api_server_count"),
        ("seed", True, "seed"),
        ("mm_processor_cache_gb", -1, "mm_processor_cache_gb"),
        ("trust_remote_code", "false", "boolean"),
        ("async_scheduling", 1, "boolean"),
        ("use_replayssm", "false", "boolean"),
        ("additional_config.replayssm_config.defer_flush", "false", "boolean"),
        ("additional_config.replayssm_config.unknown", True, "unknown"),
        ("reasoning_parser", "--help", "reasoning_parser"),
        ("speculative_config.num_speculative_tokens", 0, "num_speculative_tokens"),
        ("speculative_config.method", "dflash", "mtp"),
        ("max_num_batched_tokens", 1, "max_num_batched_tokens"),
        ("compilation_config.cache_dir", "/tmp/shared", "unknown"),
        ("compilation_config.cudagraph_capture_sizes", [], "cudagraph_capture_sizes"),
        ("compilation_config.cudagraph_capture_sizes", [1, False], "cudagraph_capture_sizes"),
        ("mooncake.decode.devices", [1, 2], "disjoint"),
        ("mooncake.decode.kv_port", 53002, "conflicting"),
        ("mooncake.prefill.kv_port", 65535, "kv_port"),
        ("mooncake.prefill.port", 8900, "conflicting"),
        ("mooncake.kv_connector_extra_config", {"use_layerwise": True}, "pull"),
        ("mooncake.decode.engine_id", "0", "engine_id"),
        ("mooncake.prefill.env", {"OMP_NUM_THREADS": 1}, "env"),
        ("proxy.port", 58012, "conflicting"),
        ("proxy.port", 9510, "conflicting"),
        ("mooncake.prefill.tensor_parallel_size", 2, "unknown"),
    ],
)
def test_invalid_target(tmp_path, setting, value, error):
    split = setting.startswith(("mooncake.", "proxy."))
    target = json.loads((DEFAULT_SPLIT_CONFIG if split else DEFAULT_CONFIG).read_text())
    item = target
    *parents, field = setting.split(".")
    for key in parents:
        item = item[key]
    item[field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(target))
    with pytest.raises(ValueError, match=error):
        serve_argv(load_config(path, role="prefill" if split else "fused"))


@pytest.mark.parametrize("use_replayssm", [True, False])
def test_native_executes_bare_vllm_entrypoint(tmp_path, use_replayssm):
    # A CLI probe in a fresh interpreter must work without torch-npu or a plugin installation.
    cli = tmp_path / "vllm/entrypoints/cli"
    cli.mkdir(parents=True)
    (tmp_path / "vllm/__init__.py").touch()
    (cli / "main.py").write_text("""
import json, os, sys
assert "replayssm_ascend" not in sys.modules
assert "_REPLAYSSM_ASCEND_LAUNCH" not in os.environ
assert "REPLAYSSM_VARIANT" not in os.environ
print(json.dumps([sys.argv[1:], dict(os.environ)]))
sys.exit(12)
""")
    inherited = {"VLLM_PLUGINS": "ascend,other", "TRITON_CACHE_DIR": "/t", "VLLM_CACHE_ROOT": "/v"}
    path = tmp_path / "target.json"
    path.write_text(json.dumps(dict(json.loads(DEFAULT_CONFIG.read_text()), use_replayssm=use_replayssm)))
    result = subprocess.run(
        [sys.executable, "-m", "replayssm_ascend.serve", "--config", path, "--variant", "native"],
        env={
            **inherited,
            "PYTHONPATH": str(tmp_path),
            "REPLAYSSM_VARIANT": "candidate",
            "_REPLAYSSM_ASCEND_LAUNCH": "1",
        },
        cwd=DEFAULT_CONFIG.parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 12, result.stderr
    argv, env = json.loads(result.stdout)
    assert argv == serve_argv(load_config(path), "native")
    assert ("--use-replayssm" in argv) == use_replayssm
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert inherited.items() <= env.items()
    for flag in (
        "--host",
        "--dtype",
        "--mamba-cache-dtype",
        "--mamba-ssm-cache-dtype",
        "--additional-config",
    ):
        assert flag not in argv


def test_foreground_registration_and_exit_status(monkeypatch):
    plan = serve.service_plan(load_config(), "candidate", "fused", {})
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
        assert os.environ.get("_REPLAYSSM_ASCEND_LAUNCH") == "1"
        assert sys.argv == ["vllm", *plan["vllm_argv"]]
        return 12

    def supervise(commands, log_root, *, banner):
        assert set(commands) == {"fused"}
        assert log_root is None
        assert json.loads(banner.removeprefix("[replayssm] ")) == plan
        argv, env = commands["fused"]
        assert argv == [sys.executable, "-u", "-m", "replayssm_ascend._candidate", *plan["vllm_argv"]]
        assert "_REPLAYSSM_ASCEND_LAUNCH" not in env
        with patch.dict(os.environ, env, clear=True):
            result = serve.run_candidate(plan["vllm_argv"])
            assert "_REPLAYSSM_ASCEND_LAUNCH" not in os.environ
            return result

    monkeypatch.setattr(serve, "run_services", supervise)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", SimpleNamespace(main=cli))
    with patch.dict(os.environ, REPLAYSSM_VARIANT="candidate", _REPLAYSSM_ASCEND_LAUNCH="1"):
        assert serve.run_service(plan) == 12
    assert events == ["candidate", "hook", "launch"]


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
runpy.run_module("replayssm_ascend._candidate", run_name="__mp_main__")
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
    assert result.stdout.strip() == ("registered" if launched and variant == "candidate" else "")


def test_real_vllm_serve_parser(tmp_path: Path):
    pytest.importorskip("vllm")
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    plain = parser.parse_args(serve_argv(dict(load_config(), use_replayssm=False), "native"))
    assert vars(plain) == vars(parser.parse_args(BARE_SERVE.copy()))
    native = parser.parse_args(serve_argv(load_config(), "native"))
    assert vars(native) == vars(parser.parse_args([*BARE_SERVE, "--use-replayssm"]))
    defaults = parser.parse_args(serve_argv(load_config(), "candidate"))
    assert defaults.served_model_name == ["qwen3.8"]
    assert (defaults.api_server_count, defaults.port) == (1, 1010)
    assert (defaults.tensor_parallel_size, defaults.data_parallel_size) == (2, 1)
    assert (defaults.max_num_seqs, defaults.max_model_len, defaults.max_num_batched_tokens) == (64, 133120, 2048)
    assert (defaults.seed, defaults.gpu_memory_utilization) == (1024, 0.92)
    assert defaults.async_scheduling and defaults.trust_remote_code
    assert defaults.allowed_local_media_path == "/"
    assert (defaults.mm_processor_cache_gb, defaults.mm_encoder_tp_mode) == (0, "data")
    assert defaults.distributed_executor_backend == "mp"
    assert defaults.reasoning_parser == "qwen3"
    assert defaults.all2all_backend == "allgather_reducescatter"
    alternate = tmp_path / "no-prefix.json"
    settings = json.loads(DEFAULT_CONFIG.read_text())
    settings.update(enable_prefix_caching=False, mamba_cache_mode="none")
    alternate.write_text(json.dumps(settings))
    for role in ROLES:
        for variant in VARIANTS:
            eager = variant == "native"
            path = (alternate if eager else DEFAULT_CONFIG) if role == "fused" else DEFAULT_SPLIT_CONFIG
            config = load_config(path, role=role, eager=eager)
            parsed = parser.parse_args(serve_argv(config, variant))
            assert parsed.model_tag == config["model"]
            assert parsed.use_replayssm is True
            assert parsed.enable_prefix_caching == (role == "fused" and not eager)
            assert parsed.enforce_eager == eager
            assert parsed.speculative_config == config["speculative_config"]
            assert (parsed.kv_transfer_config is not None) == (role != "fused")
            assert parsed.disable_hybrid_kv_cache_manager is config.get("disable_hybrid_kv_cache_manager")
            expected = config["additional_config"].copy()
            if variant == "native":
                expected.pop("replayssm_config")
            assert parsed.additional_config == expected
            if role != "fused":
                assert parsed.kv_transfer_config.kv_port == config["kv_transfer_config"]["kv_port"]
                assert parsed.kv_transfer_config.engine_id == config["kv_transfer_config"]["engine_id"]
            if not eager:
                assert parsed.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
                sizes = config["compilation_config"]["cudagraph_capture_sizes"]
                assert parsed.compilation_config.cudagraph_capture_sizes == sizes
