"""Exercise the real shell entry point without requiring Ascend devices."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from replayssm_ascend.config import DEFAULT_CONFIG, DEFAULT_SPLIT_CONFIG

SCRIPT = DEFAULT_CONFIG.parents[1] / "scripts/install_serve.sh"


def launch(root: Path, *args):
    return subprocess.run(
        ["/bin/bash", SCRIPT, "--log-dir", root / "logs", *args],
        cwd=root,
        env={
            "PATH": "/no-uv",
            "REPLAYSSM_PYTHON": sys.executable,
            "PYTHONPATH": str(root),
            "LD_LIBRARY_PATH": "/runtime",
            "http_proxy": "http://invalid",
            "HTTPS_PROXY": "http://invalid",
            "ALL_PROXY": "http://invalid",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_plan_split_and_standalone_roles_match(tmp_path):
    args = ["--plan", "--model", "/shared/my model", "--mtp", "3"]
    plan = json.loads(launch(tmp_path, "--pd-split", *args).stdout)
    assert set(plan) == {"prefill", "decode", "proxy"}
    assert plan["proxy"]["argv"] == [
        sys.executable,
        "-u",
        "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py",
        "--host",
        "127.0.0.1",
        "--port",
        "1010",
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        "9510",
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        "8900",
    ]
    for role, devices in (("prefill", "0,1"), ("decode", "2,3")):
        child = plan[role]
        assert child == json.loads(launch(tmp_path, "--role", role, *args).stdout)
        assert child["variant"] == "candidate"
        assert child["config"]["model"] == "/shared/my model"
        assert child["config"]["speculative_config"] == {"method": "qwen3_5_mtp", "num_speculative_tokens": 3}
        assert child["config"]["additional_config"] == {
            "enable_fused_mc2": 2,
            "enable_cpu_binding": True,
            "enable_flashcomm1": True,
            "replayssm_config": {"defer_flush": True},
        }
        env = child["env"]
        assert env["REPLAYSSM_ROLE"] == role
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == devices
        assert env["LD_LIBRARY_PATH"] == "/usr/local/Ascend/cann/opp/vendors/custom_transformer/op_api/lib/:/runtime"
        assert env["HCCL_SOCKET_IFNAME"] == env["GLOO_SOCKET_IFNAME"] == env["TP_SOCKET_IFNAME"] == "enp209s0f3"
        assert env["IP_ADDRESS"] == env["HCCL_IF_IP"] == "127.0.0.1"
        assert env["VLLM_LOGGING_LEVEL"] == "DEBUG"
    assert plan["prefill"]["env"]["VLLM_USE_V1"] == "1" and "VLLM_USE_V1" not in plan["decode"]["env"]
    assert plan["decode"]["env"]["HCCL_BUFFSIZE"] == "4096" and "HCCL_BUFFSIZE" not in plan["prefill"]["env"]
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    "args",
    [
        ("--pd-split", "--role", "decode"),
        ("--pd-split", "--config", DEFAULT_CONFIG),
        ("--role", "prefill", "--config", DEFAULT_CONFIG),
        ("--config", DEFAULT_SPLIT_CONFIG),
    ],
)
def test_wrong_deployment_or_profile_is_rejected(tmp_path, args):
    result = launch(tmp_path, "--plan", *args)
    assert result.returncode == 2 and "Traceback" not in result.stderr


@pytest.mark.parametrize("variant", ["native", "candidate"])
def test_actual_script_separates_processes_and_logs(tmp_path, variant):
    # An upstream CLI stand-in verifies the arguments and environment after exec.
    cli = tmp_path / "vllm/entrypoints/cli"
    cli.mkdir(parents=True)
    (tmp_path / "vllm/__init__.py").touch()
    if variant == "candidate":
        # Keep the real plugin's compatibility checks. Stand in for the NPU and CLI.
        from tests.unit.test_release import release_tree

        release_tree(tmp_path)
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git/HEAD").write_text("abcdef12" * 5)
        (tmp_path / "torch_npu.py").touch()
        (tmp_path / "vllm/platforms.py").write_text(
            "from types import SimpleNamespace\ncurrent_platform = SimpleNamespace(device_type='npu')\n"
        )
    (cli / "main.py").write_text("""
import json, os, sys, time
from pathlib import Path
assert '--use-replayssm' in sys.argv
candidate = __name__ != '__main__'
if candidate:
    from replayssm_ascend import plugin
    assert plugin._active == 'candidate'
    assert os.environ['_REPLAYSSM_ASCEND_LAUNCH'] == '1'
else:
    assert '_REPLAYSSM_ASCEND_LAUNCH' not in os.environ
if '--kv-transfer-config' not in sys.argv:
    print('only fused')
    sys.exit(0)
assert not {'http_proxy','HTTPS_PROXY','ALL_PROXY'}.intersection(os.environ)
extra = json.loads(sys.argv[sys.argv.index('--additional-config')+1])
assert extra == {'enable_fused_mc2': 2, 'enable_cpu_binding': True, 'enable_flashcomm1': True}
transfer = json.loads(sys.argv[sys.argv.index('--kv-transfer-config')+1])
role = transfer['kv_role']
def main():
    print(role, os.environ['ASCEND_RT_VISIBLE_DEVICES'], candidate, flush=True)
    Path(os.environ['PYTHONPATH'], role).touch()
    time.sleep(20)
if __name__ == '__main__':
    main()
""")
    proxy = tmp_path / "mock proxy.py"
    proxy.write_text("""
import os, sys, time
from pathlib import Path
assert not {'http_proxy','HTTPS_PROXY','ALL_PROXY','ASCEND_RT_VISIBLE_DEVICES','HCCL_IF_IP'}.intersection(os.environ)
assert sys.argv[sys.argv.index('--prefiller-ports')+1] == "9511"
assert sys.argv[sys.argv.index('--decoder-ports')+1] == "8901"
deadline = time.monotonic()+10
while not all(Path(__file__).with_name(role).exists() for role in ('kv_producer','kv_consumer')):
    assert time.monotonic() < deadline
    time.sleep(.05)
print('proxy only', file=sys.stderr)
sys.exit(13)
""")
    target = json.loads(DEFAULT_SPLIT_CONFIG.read_text())
    target["proxy"]["script"] = str(proxy)
    target["mooncake"]["prefill"]["port"] = 9511
    target["mooncake"]["decode"]["port"] = 8901
    path = tmp_path / "split.json"
    path.write_text(json.dumps(target))
    # The launcher runs without git on PATH. Check the result independently
    # against this project's checkout, not the test cwd or the Ascend submodule.
    root = SCRIPT.parents[1]
    commit = "unknown"
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    header = f"[replayssm] commit={commit}"

    def check_log(path):
        stamp, suffix = path.parent.name.rsplit("_", 1)
        datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S_%f")
        assert suffix == commit[:12]
        first, *lines = path.read_text().splitlines()
        assert first.startswith(header + " vllm_version=")
        assert " vllm_commit=" in first and " ascend_version=" in first and " ascend_commit=" in first
        if variant == "candidate" and path.name != "proxy.log":
            (revision,) = [line for line in lines if line.startswith("ReplaySSM pid=")]
            assert f"ascend={tmp_path}/vllm_ascend ascend_commit={'abcdef12' * 5}" in revision
            lines.remove(revision)
        return lines

    result = launch(tmp_path, "--pd-split", "--config", path, "--variant", variant)
    assert result.returncode == 13, result.stderr
    assert result.stdout.count(header) == 1
    assert "proxy only" in result.stdout
    assert "kv_producer" not in result.stdout and "kv_consumer" not in result.stdout
    (directory,) = (tmp_path / "logs/pd_split").iterdir()
    assert {p.name: check_log(p) for p in directory.iterdir()} == {
        "prefill.log": [f"kv_producer 0,1 {variant == 'candidate'}"],
        "decode.log": [f"kv_consumer 2,3 {variant == 'candidate'}"],
        "proxy.log": ["proxy only"],
    }
    result = launch(tmp_path, "--variant", variant)
    assert result.returncode == 0 and "only fused" in result.stdout
    assert result.stdout.count(header) == 1
    (fused,) = (tmp_path / "logs/pd_fusion").glob("*/fused.log")
    *banner, last = check_log(fused)
    assert last == "only fused"
    if variant == "candidate":
        (plan,) = banner
        assert json.loads(plan.removeprefix("[replayssm] "))["variant"] == variant
    else:
        assert not banner
    proxy.unlink()
    result = launch(tmp_path, "--pd-split", "--config", path)
    assert result.returncode == 2 and "proxy.script" in result.stderr
    assert list((tmp_path / "logs/pd_split").iterdir()) == [directory]
