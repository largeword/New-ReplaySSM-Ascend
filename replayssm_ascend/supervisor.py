"""Keep the launcher in the foreground and own the lifetime of its services."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from pathlib import Path

from ._revision import git_commit, upstream_revisions
from ._split_errors import SplitErrors


def _log_directory(log_root: Path, commit: str) -> Path:
    directory = log_root / f"{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_{commit[:12]}"
    directory.mkdir(parents=True)
    return directory


@contextmanager
def _adopt_workers():
    """On Linux, collect orphaned workers even if they created a new session."""
    children = Path("/proc/thread-self/children")
    # Use only a dedicated launcher with no pre-existing children. Never
    # enumerate machine-wide PIDs or match another service by port or name.
    if sys.platform != "linux" or not children.is_file() or children.read_text().strip():
        yield
        return
    prctl = ctypes.CDLL(None).prctl
    set_subreaper, get_subreaper = 36, 37  # Linux PR_{SET,GET}_CHILD_SUBREAPER
    previous = ctypes.c_int()
    if prctl(get_subreaper, ctypes.byref(previous), 0, 0, 0) or prctl(set_subreaper, 1, 0, 0, 0):
        print("[replayssm] subreaper unavailable, using process groups only", file=sys.stderr)
        yield
        return
    try:
        yield
    finally:
        try:
            # The service leaders have been stopped and waited for. Killing an
            # adopted worker may expose another generation of descendants.
            deadline = time.monotonic() + 2
            while pids := children.read_text().split():
                for pid in map(int, pids):
                    with suppress(ChildProcessError, ProcessLookupError):
                        if os.waitpid(pid, os.WNOHANG)[0] == 0:
                            os.kill(pid, signal.SIGKILL)
                if time.monotonic() >= deadline:
                    print("[replayssm] timed out reaping workers", file=sys.stderr)
                    break
                time.sleep(0.01)
        finally:
            prctl(set_subreaper, previous.value, 0, 0, 0)


def _stop(children: dict[str, subprocess.Popen], force: Callable[[], bool]) -> None:
    # A server may have exited before its model workers. Signal its group anyway.
    for child in children.values():
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 3
    while not force() and time.monotonic() < deadline:
        if all(child.poll() is not None for child in children.values()):
            break
        time.sleep(0.05)
    for child in children.values():
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            child.wait(timeout=1)


def run_split(commands: dict[str, tuple[list[str], dict[str, str]]], log_root: Path) -> int:
    """Launch both backends before starting the public proxy."""
    return run_services({role: commands[role] for role in ("prefill", "decode", "proxy")}, log_root)


def run_services(
    commands: dict[str, tuple[list[str], dict[str, str]]],
    log_root: Path | None,
    *,
    banner: str | None = None,
) -> int:
    """Show the single server or the split proxy, retaining independent logs."""
    split = "proxy" in commands
    visible = "proxy" if split else next(iter(commands))
    commit = git_commit(Path(__file__).resolve().parents[1]) if log_root else "unknown"
    directory = _log_directory(log_root, commit) if log_root else None
    header = f"[replayssm] commit={commit} {upstream_revisions()}\n".encode() if directory else None
    children = {}
    stopped = 0
    force = False
    readers = {}
    errors = SplitErrors(directory) if split and directory else None

    def follow(role: str) -> bool:
        # Services write directly to disk. Follow with a separate read offset
        # so the supervisor never waits for a worker to close an inherited pipe.
        if not (chunk := readers[role].read(65536)):
            return False
        if role == visible:
            with suppress(BrokenPipeError):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        if errors:
            errors.observe(role, chunk)
        return True

    def drain_log():
        # Drain only after process-group and detached-worker cleanup.
        while follow(visible):
            pass

    def request_stop(signum, frame):
        # Never raise between Popen and recording the child's process group.
        nonlocal stopped, force
        if stopped:
            force = True
        else:
            stopped = signum

    with ExitStack() as stack, _adopt_workers():
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, request_stop)
            stack.callback(signal.signal, sig, previous)
        try:
            for role, (argv, env) in commands.items():
                if stopped:
                    return 128 + stopped
                log = None
                if directory:
                    path = directory / f"{role}.log"
                    print(f"[replayssm] {role} log: {path}", flush=True)
                    log = stack.enter_context(path.open("xb", buffering=0))
                    log.write(header)
                    readers[role] = stack.enter_context(path.open("rb", buffering=0))
                    if role == visible:
                        stack.callback(drain_log)
                if banner and role == visible:
                    if log:
                        log.write((banner + "\n").encode())
                    else:
                        print(banner, flush=True)
                try:
                    children[role] = subprocess.Popen(
                        argv,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT if log else None,
                        start_new_session=True,
                    )
                except OSError as exc:
                    print(f"[replayssm] cannot launch {role}: {exc}", file=sys.stderr)
                    return 1
            while not stopped:
                # Service each log once per round so a noisy role cannot starve the others.
                busy = False
                for role in readers:
                    busy |= follow(role)
                exited = {role: code for role, child in children.items() if (code := child.poll()) is not None}
                if errors:
                    if (status := errors.check(exited)) is not None:
                        return status
                elif exited:
                    code = exited[visible]
                    return 128 - code if code < 0 else code
                if not busy:
                    time.sleep(0.05)
            return 128 + stopped
        finally:
            _stop(children, lambda: force)
