"""Read one AISBench perf run and recover its formal perf_counter window."""

import csv
import io
import json
import math
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Result:
    ttft_ms: float
    tpot_ms: float | None
    start: float
    end: float
    directory: Path


def _latencies(path: Path, requests: int, columns: dict[str, str]) -> dict[str, float]:
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, strict=True):
            name = row["Performance Parameters"]
            if name not in columns or row["Stage"] != "total":
                continue
            if name in values or int(row["N"]) != requests:
                raise ValueError(f"{name} must have one total row covering {requests} requests")
            raw = row[columns[name]]
            if not raw or not raw.endswith(" ms"):
                raise ValueError(f"{name} requires a value in ms, got {raw!r}")
            value = float(raw.removesuffix(" ms"))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name} latency {raw!r}")
            values[name] = value
    if missing := columns.keys() - values.keys():
        raise ValueError(f"Missing total metrics: {sorted(missing)}")
    return values


def _load_times(db: sqlite3.Connection, key: int) -> np.ndarray:
    row = db.execute("SELECT arr_blob FROM numpy_store WHERE id = ?", (key,)).fetchone()
    if not row:
        raise ValueError(f"Missing time_points reference {key}")
    return np.load(io.BytesIO(row[0]), allow_pickle=False)


def validated_times(raw, index: int, *, single_token: bool) -> np.ndarray:
    times = np.asarray(raw)
    if (
        times.ndim != 1
        or times.size < (2 if single_token else 3)
        or times.dtype.kind not in "fiu"
        or not np.isfinite(times).all()
        or (times[1:] < times[:-1]).any()
        or times[0] >= times[1]
        or (not single_token and times[1] >= times[-1])
    ):
        raise ValueError(f"Invalid time_points for request {index}")
    return times


def _window(details: Path, requests: int, single_token: bool) -> tuple[float, float]:
    # Each worker can have its own SQLite store. Resolve only the referenced
    # time arrays, leaving prompts and generated text out of memory.
    seen = set()
    start, end = math.inf, -math.inf
    databases = {}
    with ExitStack() as stack, details.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            index = item["id"]
            if type(index) is not int or index in seen:
                raise ValueError(f"Invalid or repeated request id {index!r}")
            seen.add(index)
            if item["success"] is not True or item.get("error_info"):
                raise ValueError(f"Request {index} failed: {item.get('error_info')}")
            tokens = item.get("output_tokens")
            if single_token:
                if type(tokens) is not int or tokens != 1:
                    raise ValueError(f"Request {index} expected a single output token, got {tokens!r}")
            elif tokens is not None and (type(tokens) is not int or tokens < 2):
                raise ValueError(f"Request {index} produced fewer than two tokens")

            raw = item["time_points"]
            if isinstance(raw, dict):
                name = item["db_name"]
                key = raw["__db_ref__"]
                if Path(name).name != name or not name.endswith(".db") or type(key) is not int:
                    raise ValueError(f"Invalid time_points reference for request {index}")
                if name not in databases:
                    path = details.parent / "db_data" / name
                    db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
                    databases[name] = stack.enter_context(closing(db))
                raw = _load_times(databases[name], key)

            times = validated_times(raw, index, single_token=single_token)
            start = min(start, float(times[0]))
            end = max(end, float(times[-1]))
    if len(seen) != requests:
        raise ValueError(f"Expected {requests} formal requests, got {len(seen)}")
    return start, end


def read_result(
    work_dir: Path,
    *,
    requests: int,
    batch_size: int,
    ttft_stat: str,
    tpot_stat: str,
    single_token: bool = False,
) -> Result:
    """Validate native summaries and request details without recalculating AISBench statistics."""
    if not 1 <= batch_size <= requests:
        raise ValueError("Expected requests >= batch_size >= 1")
    reports = list(work_dir.glob("*/performances/*/*.csv"))
    if len(reports) != 1:
        raise ValueError(f"Expected one AISBench report in {work_dir}, found {len(reports)}")
    report = reports[0]
    try:
        common = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
        for name, expected in (
            ("Total Requests", requests),
            ("Failed Requests", 0),
            ("Success Requests", requests),
            ("Max Concurrency", batch_size),
        ):
            value = common[name]["total"]
            if type(value) is not int or value != expected:
                raise ValueError(f"{name} expected {expected}, got {value!r}")
        columns = {"TTFT": ttft_stat}
        if not single_token:
            columns["TPOT"] = tpot_stat
        metrics = _latencies(report, requests, columns)
        start, end = _window(report.with_name(report.stem + "_details.jsonl"), requests, single_token)
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        EOFError,
        OverflowError,
        csv.Error,
        sqlite3.Error,
    ) as exc:
        raise ValueError(f"Invalid AISBench report {report}: {exc}") from exc
    return Result(metrics["TTFT"], metrics.get("TPOT"), start, end, report.parent)
