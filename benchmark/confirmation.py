"""Fail a confirmation only if even zero latency on all unseen requests cannot save it."""

import json
import math
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

from config import Settings

from .native import _load_times, validated_times


@dataclass
class EarlyStop(Exception):
    completed_requests: int
    metric: str
    statistic: str
    lower_bound_ms: float
    limit_ms: float


def lower_bound_ms(seconds: list[float], total: int, statistic: str) -> float:
    """Match the native total statistic with a virtual prefix of zeroes."""
    missing = total - len(seconds)
    if statistic == "Average":
        value = math.fsum(seconds) / total
    elif statistic == "Max":
        value = max(seconds)
    elif statistic == "Min":
        value = 0 if missing else min(seconds)
    else:
        # NumPy's default linear interpolation without allocating N zeroes.
        percentile = 50 if statistic == "Median" else int(statistic[1:])
        rank, fraction = divmod((total - 1) * percentile, 100)
        index = rank - missing
        if index < -1:
            return 0.0
        ordered = sorted(seconds)
        value = ordered[index] if index >= 0 else 0.0
        if fraction:
            value += (ordered[index + 1] - value) * (fraction / 100)
    # AISBench rounds seconds to four decimals before converting to ms.
    # Bias exact rounding ties toward finishing the benchmark.
    return round(round(max(0.0, value - 1e-9), 4) * 1000, 4)


class ConfirmationMonitor:
    """Tail only committed formal request details, never the server or progress bar."""

    def __init__(self, work: Path, cfg: Settings, count: int):
        self.work = work
        self.count = count
        self.cfg = cfg
        self.offsets: dict[Path, int] = {}
        self.seen: set[int] = set()
        self.ttft: list[float] = []
        self.tpot: list[float] = []
        self.disabled = False

    def _read(self, path: Path):
        offset = self.offsets.get(path, 0)
        if path.stat().st_size == offset:
            return
        with path.open("rb") as file, ExitStack() as stack:
            file.seek(offset)
            db = None
            while raw := file.readline():
                if not raw.endswith(b"\n"):
                    return
                item = json.loads(raw)
                index = item["id"]
                if type(index) is not int or index in self.seen or not 0 <= index < self.count:
                    raise ValueError("Unexpected request id")
                tokens = item["output_tokens"]
                if (
                    type(tokens) is not int
                    or tokens < 2
                    or item["success"] is not True
                    or item.get("error_info")
                ):
                    raise ValueError("Invalid confirmation request")
                times = item["time_points"]
                if isinstance(times, dict):
                    # The worker removes tmp_ from db_name only when it moves the
                    # completed database. Never open a path supplied by a record.
                    key = times["__db_ref__"]
                    if type(key) is not int or item["db_name"] != path.with_suffix(".db").name.removeprefix(
                        "tmp_"
                    ):
                        raise ValueError("Unexpected temporary timing store")
                    if db is None:
                        uri = path.with_suffix(".db").absolute().as_uri() + "?mode=ro"
                        db = stack.enter_context(closing(sqlite3.connect(uri, uri=True, timeout=0)))
                    times = _load_times(db, key)
                times = validated_times(times, index, single_token=False)
                first = float(times[1] - times[0])
                self.ttft.append(first)
                self.tpot.append((float(times[-1] - times[0]) - first) / (tokens - 1))
                self.seen.add(index)
                self.offsets[path] = file.tell()

    def check(self):
        if self.disabled:
            return
        before = len(self.seen)
        try:
            for path in self.work.glob("*/performances/*/tmp/tmp_*.jsonl"):
                self._read(path)
        except (sqlite3.OperationalError, FileNotFoundError):
            # A worker may be committing or moving its per-process files.
            return
        except (ValueError, TypeError, KeyError, OSError, EOFError, OverflowError, sqlite3.Error):
            # Unknown formats or failed requests must go through ordinary native validation.
            self.disabled = True
            return
        completed = len(self.seen)
        if completed == before or completed >= self.count:
            return
        for metric, values, column, limit in (
            ("TTFT", self.ttft, self.cfg.ttft_stat, self.cfg.ttft_ms),
            ("TPOT", self.tpot, self.cfg.tpot_stat, self.cfg.tpot_ms),
        ):
            bound = lower_bound_ms(values, self.count, column)
            if bound > limit:
                raise EarlyStop(completed, metric, column, bound, limit)
