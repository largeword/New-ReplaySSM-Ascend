import fcntl
import sys

import pytest

from replayssm_ascend._split_errors import SplitErrors
from replayssm_ascend.supervisor import run_split

ROLES = ("prefill", "decode", "proxy")
SERVICE = r"""
import fcntl, subprocess, sys, time
from pathlib import Path

root, role, source, scenario = sys.argv[1:]
root = Path(root)
guard = (root / role).open("w")
fcntl.flock(guard, fcntl.LOCK_EX)
if role == "proxy":
    # Inherit the lock so it remains held if the worker outlives the proxy.
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"], pass_fds=(guard.fileno(),))
elif scenario == "noise":
    print("INFO backend processed 42 requests with 0 errors")
    print("WARNING backend error reporting disabled", file=sys.stderr)
    print("DEBUG backend log level is ERROR")
print("ready", file=guard, flush=True)

if role == source:
    deadline = time.monotonic() + 5
    for name in ("prefill", "decode", "proxy"):
        path = root / name
        while not (path.exists() and path.stat().st_size):
            assert time.monotonic() < deadline
            time.sleep(0.01)
    if scenario == "exit":
        print("cannot load model weights", end="", file=sys.stdout if role == "prefill" else sys.stderr)
        sys.exit(23)
    if scenario == "error":
        print("(EngineCore_DP0 pid=123) ERROR 12-30 17:00:01 [core.py:123] NPU execution failed")
    if scenario == "traceback":
        print('Traceback (most recent call last):\n  File "core.py", line 123\nRuntimeError: KV transfer failed',
              file=sys.stderr)
    if scenario == "proxy-error":
        print("2026-12-30 12:34:56,123 ERROR [proxy] Streaming from decoder interrupted")
    if scenario == "http":
        print('INFO:     127.0.0.1:1234 - "POST /v1/chat/completions HTTP/1.1" 502 Bad Gateway')
    if scenario == "noise":
        print("2026-12-30 12:34:56,123 WARNING [proxy] Attempt 1 failed for /completions")
        print('INFO:     127.0.0.1:1234 - "GET /health HTTP/1.1" 503 Service Unavailable')
        print('INFO:     127.0.0.1:1234 - "POST /v1/completions HTTP/1.1" 400 Bad Request')
        time.sleep(0.4)
        print("proxy finished")
        sys.exit(19)
time.sleep(8)
sys.exit(97)
"""


def run_case(tmp_path, source, scenario):
    commands = {
        role: ([sys.executable, "-u", "-c", SERVICE, str(tmp_path), role, source, scenario], {}) for role in ROLES
    }
    root = tmp_path / "logs"
    status = run_split(commands, root)
    for role in ROLES:
        with (tmp_path / role).open() as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (directory,) = root.iterdir()
    return status, directory


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_backend_exit_shows_unterminated_diagnostic(tmp_path, capsys, role):
    status, directory = run_case(tmp_path, role, "exit")
    err = capsys.readouterr().err
    assert status == 23
    assert f"{role} exited (23)" in err
    assert "cannot load model weights" in err
    assert str(directory / f"{role}.log") in err


@pytest.mark.parametrize(
    "role,scenario,diagnostic",
    [("prefill", "error", "NPU execution failed"), ("decode", "traceback", "RuntimeError: KV transfer failed")],
)
def test_live_backend_error_stops_deployment(tmp_path, capsys, role, scenario, diagnostic):
    status, directory = run_case(tmp_path, role, scenario)
    err = capsys.readouterr().err
    assert status not in (0, 97), "supervisor waited for service exit"
    assert role in err and diagnostic in err
    assert str(directory / f"{role}.log") in err


@pytest.mark.parametrize(
    "scenario,diagnostic", [("proxy-error", "Streaming from decoder interrupted"), ("http", "502 Bad Gateway")]
)
def test_live_proxy_error_stops_deployment(tmp_path, capsys, scenario, diagnostic):
    status, directory = run_case(tmp_path, "proxy", scenario)
    output = capsys.readouterr()
    assert status == 1
    assert "proxy reported an error" in output.err and str(directory / "proxy.log") in output.err
    assert output.out.count(diagnostic) == 1


def test_both_roles_report_fragmented_errors_before_an_exit(tmp_path, capsys):
    errors = SplitErrors(tmp_path)
    chunks = {
        "prefill": [b"INFO ready\n(Worker_TP1 pid=3) \x1b[31mER", b"ROR\x1b[0m cannot create channel\n"],
        "decode": [b'{"levelname":"CRI', b'TICAL","message":"KV transfer aborted"}\n'],
    }
    for index in range(2):
        for role, parts in chunks.items():
            with (tmp_path / f"{role}.log").open("ab") as log:
                log.write(parts[index])
            errors.observe(role, parts[index])
    assert errors.check({"proxy": 17}) == 17
    err = capsys.readouterr().err
    assert "prefill reported an error" in err and "cannot create channel" in err
    assert "decode reported an error" in err and "KV transfer aborted" in err
    assert "INFO ready" not in err


def test_ordinary_backend_logs_stay_private_and_do_not_stop_services(tmp_path, capsys):
    status, directory = run_case(tmp_path, "proxy", "noise")
    output = capsys.readouterr()
    assert status == 19
    assert "proxy finished" in output.out
    for role in ("prefill", "decode"):
        header, *lines = (directory / f"{role}.log").read_text().splitlines()
        assert header.startswith("[replayssm] commit=")
        assert len(lines) == 3
        assert all(line not in output.out + output.err for line in lines)
