"""Append the aisbench_auto_tools_prefix CSV using structured AISBench reports."""

import csv
import json
import math
from datetime import datetime
from pathlib import Path

from .native import Result


def _number(value, unit: str = "") -> float | None:
    if value is None or value == "":
        return None
    if unit:
        if not isinstance(value, str) or not value.endswith(unit):
            raise ValueError(f"Expected a value in {unit.strip()}, got {value!r}")
        value = value.removesuffix(unit)
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid AISBench metric {value!r}")
    return number


def append_legacy(
    path: Path,
    result: Result,
    model_path: Path,
    request_rate: float,
    npu_num: int,
    repeat_rate: float,
) -> None:
    """Preserve the original column order and units. Missing metrics stay empty."""
    if npu_num < 1:
        raise ValueError("npu_num must be positive")
    (report,) = result.directory.glob("*.csv")
    common = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    with report.open(encoding="utf-8-sig", newline="") as file:
        metrics = {
            item["Performance Parameters"]: item
            for item in csv.DictReader(file, strict=True)
            if item["Stage"] == "total"
        }

    def stat(name: str, column: str = "Average", unit: str = " ms"):
        return _number(metrics.get(name, {}).get(column), unit)

    def total(name: str, unit: str):
        return _number(common.get(name, {}).get("total"), unit)

    duration = total("Benchmark Duration", " ms")
    output = total("Output Token Throughput", " token/s")
    throughput = total("Total Token Throughput", " token/s")
    qps = total("Request Throughput", " req/s")
    prefill = stat("PrefillTokenThroughput", unit=" token/s")
    if prefill is None:
        prefill = total("Prefill Token Throughput", " token/s")
    row = {
        "model_name": model_path.name,
        "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_len": stat("InputTokens", unit=""),
        "output_len": stat("OutputTokens", unit=""),
        "total_req": common["Total Requests"]["total"],
        "max_cc": common["Max Concurrency"]["total"],
        "cc": total("Concurrency", ""),
        "rr": request_rate,
        "repeat_rate": repeat_rate,
        "TTFT avg": stat("TTFT"),
        "TTFT P90": stat("TTFT", "P90"),
        "TPOT avg": stat("TPOT") if result.tpot_ms is not None else None,
        "TPOT SLO_P90": stat("TPOT", "P90") if result.tpot_ms is not None else None,
        "E2E_time": duration / 1000 if duration is not None else None,
        "output_throughput": output,
        "single_output_throughput": output / npu_num if output is not None else None,
        "E2E_throughput": throughput,
        "single_E2E_throughput": throughput / npu_num if throughput is not None else None,
        "qps": qps,
        "qpm": qps * 60 if qps is not None else None,
        "input_token_throughput": total("Input Token Throughput", " token/s"),
        "prefill_token_throughput": prefill,
        "E2EL avg": stat("E2EL"),
        "E2EL P90": stat("E2EL", "P90"),
    }
    with path.open("a+", encoding="utf-8", newline="") as file:
        file.seek(0)
        header = next(csv.reader(file), None)
        if header is not None and header != list(row):
            raise ValueError(f"Unexpected AISBench result columns in {path}")
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=list(row))
        if header is None:
            writer.writeheader()
        writer.writerow(row)
