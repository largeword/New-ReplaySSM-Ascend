import fcntl
import signal
import subprocess
import sys
import time

import pytest

from replayssm_ascend.supervisor import run_split

ROLES = ("prefill", "decode", "proxy")


def test_split_failure_stops_workers_and_keeps_separate_logs(tmp_path, capsys):
    # The proxy waits for both servers and spawns a worker that ignores TERM.
    # The worker holds a lock so we can detect a leak after the proxy has exited.
    worker = """
import fcntl, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open('worker', 'w') as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    print('ready', flush=True)
    time.sleep(30)
"""
    server = """
import os, subprocess, sys, time
from pathlib import Path
os.chdir(os.environ['ROOT'])
role = os.environ['ROLE']
assert os.getpid() == os.getpgrp()
print(role, flush=True)
print(role + ' stderr', file=sys.stderr)
Path(role).touch()
if role == 'proxy':
    deadline = time.monotonic() + 10
    while not (Path('prefill').exists() and Path('decode').exists()):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    child = subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.PIPE)
    assert child.stdout.readline().strip() == b'ready'
    sys.exit(7)
time.sleep(30)
"""
    commands = {role: ([sys.executable, "-c", server, worker], {"ROLE": role, "ROOT": str(tmp_path)}) for role in ROLES}
    root = tmp_path / "logs"
    assert run_split(commands, root) == 7
    (directory,) = root.iterdir()
    output = capsys.readouterr()
    assert "proxy exited (7)" in output.err
    for role in ROLES:
        path = directory / f"{role}.log"
        assert str(path) in output.out
        header, *lines = path.read_text().splitlines()
        assert header.startswith("[replayssm] commit=")
        assert lines == [role, f"{role} stderr"]
    with (tmp_path / "worker").open() as handle:
        deadline = time.monotonic() + 5
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline, "orphan worker still running"
                time.sleep(0.01)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_split_forwards_shutdown_and_restores_handlers(tmp_path, sig):
    # Run the signal probe in an isolated interpreter, never signal the test runner.
    probe = """
import os, signal, sys
from pathlib import Path
from replayssm_ascend.supervisor import run_split
sig = int(sys.argv[1])
original = signal.getsignal(sig)
wait = [sys.executable, '-c', 'import time; time.sleep(30)']
interrupt = [sys.executable, '-c', f'import os; os.kill(os.getppid(), {sig})']
commands = {role: (wait, {}) for role in ('prefill', 'decode')}
commands['proxy'] = (interrupt, {})
status = run_split(commands, Path(sys.argv[2]))
assert signal.getsignal(sig) == original
sys.exit(status)
"""
    result = subprocess.run([sys.executable, "-c", probe, str(int(sig)), str(tmp_path)], timeout=20)
    assert result.returncode == 128 + sig


def test_split_launch_error_and_clean_early_exit(tmp_path, capsys):
    commands = {role: ([sys.executable, "-c", "import time; time.sleep(30)"], {}) for role in ROLES}
    commands["decode"] = ([str(tmp_path / "missing")], {})
    assert run_split(commands, tmp_path) == 1
    assert "cannot launch decode" in capsys.readouterr().err
    commands["decode"] = ([sys.executable, "-c", "pass"], {})
    assert run_split(commands, tmp_path) == 1
    assert "decode exited (0)" in capsys.readouterr().err
    assert len(list(tmp_path.iterdir())) == 2
