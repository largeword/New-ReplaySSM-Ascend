"""Run the local PD pair and proxy together in the foreground."""

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path


def _log_directory(log_root: Path) -> Path:
    directory = log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    directory.mkdir(parents=True)
    return directory


def redirect_log(log_root: Path, role: str) -> None:
    """Keep a single service in the foreground, including after exec."""
    path = _log_directory(log_root) / f"{role}.log"
    with path.open("xb") as log:
        print(f"[replayssm] {role} log: {path}", flush=True)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)


def _stop(children: dict[str, subprocess.Popen]) -> None:
    # A server may have exited before its model workers. Signal its group anyway.
    for child in children.values():
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for child in children.values():
        with suppress(subprocess.TimeoutExpired):
            child.wait(timeout=max(0, deadline - time.monotonic()))
    for child in children.values():
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            child.wait(timeout=1)


def run_split(commands: dict[str, tuple[list[str], dict[str, str]]], log_root: Path) -> int:
    """Start one process group per role and stop the whole deployment on exit."""
    directory = _log_directory(log_root)
    children = {}
    stopped = 0

    def request_stop(signum, frame):
        # Never raise between Popen and recording the child's process group.
        nonlocal stopped
        stopped = signum

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        for role in ("prefill", "decode", "proxy"):
            if stopped:
                return 128 + stopped
            argv, env = commands[role]
            path = directory / f"{role}.log"
            print(f"[pd-split] {role} log: {path}", flush=True)
            with path.open("xb") as log:
                try:
                    children[role] = subprocess.Popen(
                        argv,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as exc:
                    print(f"[pd-split] cannot launch {role}: {exc}", file=sys.stderr)
                    return 1
        while not stopped:
            for role, child in children.items():
                code = child.poll()
                if code is not None:
                    print(f"[pd-split] {role} exited ({code}), stopping deployment", file=sys.stderr)
                    return 128 - code if code < 0 else code or 1
            time.sleep(0.1)
        return 128 + stopped
    finally:
        _stop(children)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
