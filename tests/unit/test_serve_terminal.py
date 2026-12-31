"""Use a controlling terminal so Ctrl+C follows the same path as a user keystroke."""

import fcntl
import json
import os
import select
import subprocess
import sys
import time

import pytest

from replayssm_ascend.config import DEFAULT_CONFIG, DEFAULT_SPLIT_CONFIG

SCRIPT = DEFAULT_CONFIG.parents[1] / "scripts/install_serve.sh"

# Each service and its worker share a lock. The test can reacquire it only
# after both have exited, even if one has been orphaned and not yet reaped.
SERVICE = """
import fcntl, json, os, subprocess, sys
from pathlib import Path

root = Path(os.environ["PYTHONPATH"])
if "--prefiller-hosts" in sys.argv:
    role = "proxy"
elif "--kv-transfer-config" in sys.argv:
    kv = json.loads(sys.argv[sys.argv.index("--kv-transfer-config") + 1])
    role = "prefill" if kv["kv_role"] == "kv_producer" else "decode"
else:
    role = "fused"

worker = '''
import os, time
from pathlib import Path
stop = Path(os.environ["PYTHONPATH"]) / "stop"
deadline = time.monotonic() + 45
while not stop.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
'''
with (root / role).open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    # On Linux, exercise a worker that a simple killpg(server.pid, ...) misses.
    detached = role == "decode" and sys.platform == "linux"
    child = subprocess.Popen([sys.executable, "-c", worker], pass_fds=(lock.fileno(),), start_new_session=detached)
    print(role + " stdout", flush=True)
    print(role + " stderr", file=sys.stderr, flush=True)
    print("ready", file=lock, flush=True)
    child.wait()
"""


def assert_exited(path):
    deadline = time.monotonic() + 3
    with path.open() as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                assert time.monotonic() < deadline, f"{path.name} or its worker survived Ctrl+C"
                time.sleep(0.02)


@pytest.mark.parametrize("split", [False, True], ids=["fused", "split"])
def test_terminal_logs_and_ctrl_c(tmp_path, split):
    cli = tmp_path / "vllm/entrypoints/cli"
    cli.mkdir(parents=True)
    (tmp_path / "vllm/__init__.py").touch()
    (cli / "main.py").write_text(SERVICE)
    logs = tmp_path / "logs"
    args = ["/bin/bash", SCRIPT, "--variant", "native", "--log-dir", logs]
    roles = ["fused"]
    if split:
        roles = ["prefill", "decode", "proxy"]
        proxy = tmp_path / "proxy.py"
        proxy.write_text(SERVICE)
        target = json.loads(DEFAULT_SPLIT_CONFIG.read_text())
        target["proxy"]["script"] = str(proxy)
        config = tmp_path / "split.json"
        config.write_text(json.dumps(target))
        args.extend(["--pd-split", "--config", config])

    # Use login_tty in an isolated interpreter, keeping pytest's own
    # foreground process group completely separate from the signal.
    master, slave = os.openpty()
    login = "import os,sys; os.login_tty(int(sys.argv[1])); os.execv('/bin/bash', sys.argv[2:])"
    proc = subprocess.Popen(
        [sys.executable, "-c", login, str(slave), *args],
        env={"REPLAYSSM_PYTHON": sys.executable, "PYTHONPATH": str(tmp_path)},
        pass_fds=(slave,),
    )
    try:
        visible = roles[-1]
        output = b""
        deadline = time.monotonic() + 12
        while not (
            all(f"{visible} {stream}".encode() in output for stream in ("stdout", "stderr"))
            and all((tmp_path / role).is_file() and (tmp_path / role).stat().st_size for role in roles)
        ):
            assert proc.poll() is None and time.monotonic() < deadline, output
            if select.select([master], [], [], 0.05)[0]:
                output += os.read(master, 65536)

        os.write(master, b"\x03")
        assert proc.wait(timeout=15) == 130
        while select.select([master], [], [], 0)[0]:
            output += os.read(master, 65536)
        (directory,) = (logs / ("pd_split" if split else "pd_fusion")).iterdir()
        for role in roles:
            text = (directory / f"{role}.log").read_text()
            for stream in ("stdout", "stderr"):
                marker = f"{role} {stream}"
                assert marker in text
                assert (marker.encode() in output) == (role == visible)
            assert_exited(tmp_path / role)
    finally:
        (tmp_path / "stop").touch()
        os.close(master)
        os.close(slave)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
