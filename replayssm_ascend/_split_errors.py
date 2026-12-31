"""Identify split-service failures even when the server process stays alive."""

import json
import re
import sys
import time
from pathlib import Path

_ANSI = re.compile(rb"\x1b\[[0-9;]*m")
# Match the level, never an arbitrary occurrence in an INFO or WARNING message.
_ERROR = re.compile(
    rb"^(?:\([^)]+\)\s*)?(?:\[rank\d+\]:?\s*)?"
    rb"(?:\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[,.]\d+)?\s+)?"
    rb"(?:\[?(?:ERROR|CRITICAL|FATAL)\b|Traceback \(most recent call last\):|"
    rb"Fatal Python error:|[\w.]*(?:Error|Exception):|"
    # The proxy can return a 502 without logging an exception. Limit this
    # check to inference access logs, excluding readiness and model probes.
    rb'INFO:\s+\S+ - "POST /v1/(?:chat/)?completions(?:\?\S*)? HTTP/[\d.]+" 5\d\d\b)'
)
_MAX_LINE = 4096
_MAX_REPORT = 16384


def _is_error(line: bytes) -> bool:
    line = _ANSI.sub(b"", line).lstrip()
    if line.startswith(b"{") and b'"levelname"' in line:
        try:
            return json.loads(line).get("levelname") in ("ERROR", "CRITICAL", "FATAL")
        except (ValueError, RecursionError):
            return False
    return bool(_ERROR.match(line))


class SplitErrors:
    def __init__(self, directory: Path):
        self.directory = directory
        self.partial: dict[str, bytes] = {}
        self.first: dict[str, bytes] = {}
        self.deadline = 0.0

    def observe(self, role: str, chunk: bytes) -> None:
        if role in self.first:
            return
        lines = (self.partial.get(role, b"") + chunk).split(b"\n")
        self.partial[role] = lines[-1][:_MAX_LINE]
        for line in lines:
            if _is_error(line):
                # Allow the traceback to finish and capture simultaneous failures.
                # A real process exit still takes precedence immediately.
                if not self.first:
                    self.deadline = time.monotonic() + 0.2
                self.first[role] = line[:_MAX_LINE]
                return

    def check(self, exited: dict[str, int]) -> int | None:
        if not exited and (not self.first or time.monotonic() < self.deadline):
            return None
        for role in dict.fromkeys([*self.first, *exited]):
            reason = f"exited ({exited[role]})" if role in exited else "reported an error"
            path = self.directory / f"{role}.log"
            print(f"[pd-split] {role} {reason}, stopping deployment. Log: {path}", file=sys.stderr)
            if role != "proxy":  # The proxy's output is already live on the terminal.
                self._show_error(path, self.first.get(role))
        # Even a clean exit breaks the deployment.
        code = next((code for code in exited.values() if code), 1)
        return 128 - code if code < 0 else code

    @staticmethod
    def _show_error(path: Path, first: bytes | None) -> None:
        try:
            with path.open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - _MAX_REPORT))
                tail = log.read(_MAX_REPORT)
        except OSError as exc:
            print(f"Cannot read {path}: {exc}", file=sys.stderr)
            tail = b""
        if first:
            start = tail.find(first)
            tail = tail[start:] if start >= 0 else first + b"\n...\n" + tail
        if tail:
            print(tail.decode("utf-8", errors="replace").rstrip(), file=sys.stderr, flush=True)
