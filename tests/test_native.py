import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from benchmark.legacy import append_legacy
from benchmark.native import Result, read_result

CSV = """Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N
TTFT,stable,1 ms,1 ms,1 ms,1 ms,1 ms,1 ms,1 ms,1
TTFT,total,60.0 ms,40 ms,80 ms,60 ms,70 ms,76 ms,79.6 ms,2
TPOT,total,32.0 ms,30 ms,34 ms,32 ms,33 ms,33.6 ms,34 ms,2
"""
TIME_POINTS = [[12.0, 12.08, 12.11, 12.14], [11.9, 11.94, 11.98, 12.008]]


def parse(work_dir, *, single_token=False):
    return read_result(
        work_dir, requests=2, batch_size=2, ttft_stat="P99", tpot_stat="Average", single_token=single_token
    )


def write_details(directory, rows):
    (directory / "synthetic_details.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def report(tmp_path):
    directory = tmp_path / "20261231_101010/performances/vllm-api-stream-chat"
    directory.mkdir(parents=True)
    (directory / "synthetic.csv").write_text(CSV)
    common = {
        "Total Requests": {"total": 2},
        "Success Requests": {"total": 2},
        "Failed Requests": {"total": 0},
        "Max Concurrency": {"total": 2},
        "Concurrency": {"total": 1.2},
    }
    (directory / "synthetic.json").write_text(json.dumps(common))
    # Workers finish out of order. Each SQLite store has its own row numbering.
    rows = [
        dict(id=1 - i, success=True, time_points=times, output_tokens=3, error_info="", db_name=f"{i}.db")
        for i, times in enumerate(TIME_POINTS)
    ]
    write_details(directory, rows)
    return directory, rows


def write_array(path, array):
    data = io.BytesIO()
    np.save(data, array)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE numpy_store (id INTEGER PRIMARY KEY, arr_blob BLOB NOT NULL)")
        conn.execute("INSERT INTO numpy_store VALUES (1,?)", (data.getvalue(),))


@pytest.mark.parametrize("sqlite", [False, True])
def test_native_window_and_selected_columns(tmp_path, report, sqlite):
    directory, rows = report
    if sqlite:
        (directory / "db_data").mkdir()
        for row in rows:
            write_array(directory / "db_data" / row["db_name"], row["time_points"])
            row["time_points"] = {"__db_ref__": 1}
        write_details(directory, rows)
    assert parse(tmp_path) == Result(79.6, 32.0, 11.9, 12.14, directory)


def test_missing_or_ambiguous_report(tmp_path, report):
    path = report[0] / "synthetic.csv"
    path.unlink()
    with pytest.raises(ValueError, match="found 0"):
        parse(tmp_path)
    path.write_text(CSV)
    (report[0] / "other.csv").write_text(CSV)
    with pytest.raises(ValueError, match="found 2"):
        parse(tmp_path)


@pytest.mark.parametrize("key", ["Total Requests", "Success Requests", "Failed Requests", "Max Concurrency"])
def test_inconsistent_summary(tmp_path, report, key):
    path = report[0] / "synthetic.json"
    common = json.loads(path.read_text())
    common[key]["total"] = 1
    path.write_text(json.dumps(common))
    with pytest.raises(ValueError, match=key):
        parse(tmp_path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("79.6 ms", "79.6 s"),
        ("32.0 ms", "NaN ms"),
        ("TPOT,total", "TPOT,stable"),
        ("34 ms,2", "34 ms,1"),
        ("P99", "P95"),
    ],
)
def test_bad_latency(tmp_path, report, old, new):
    (report[0] / "synthetic.csv").write_text(CSV.replace(old, new))
    with pytest.raises(ValueError, match="Invalid AISBench report"):
        parse(tmp_path)


@pytest.mark.parametrize(
    "fields",
    [
        {"id": 0},
        {"success": False},
        {"error_info": "timeout"},
        {"output_tokens": 1},
        {"time_points": [2, 3]},
        {"time_points": [1, 3, 2]},
        {"time_points": [0, float("inf"), 2]},
        {"time_points": {"__db_ref__": 1}},
        {"time_points": {"__db_ref__": 1}, "db_name": "../outside.db"},
    ],
)
def test_bad_request(tmp_path, report, fields):
    directory, rows = report
    rows[0].update(fields)
    write_details(directory, rows)
    with pytest.raises(ValueError, match="Invalid AISBench report"):
        parse(tmp_path)
    assert not (directory / "db_data" / "0.db").exists()


def test_reject_partial_details(tmp_path, report):
    directory, rows = report
    write_details(directory, rows[:1])
    with pytest.raises(ValueError, match="Expected 2 formal requests"):
        parse(tmp_path)


def test_numpy_objects_disallowed(tmp_path, report):
    directory, rows = report
    (directory / "db_data").mkdir()
    write_array(directory / "db_data/0.db", np.array([1.0, 1.1, 1.2], dtype=object))
    rows[0]["time_points"] = {"__db_ref__": 1}
    write_details(directory, rows)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        parse(tmp_path)


@pytest.fixture
def one_token(report):
    directory, rows = report
    (directory / "synthetic.csv").write_text(CSV.split("TPOT,total")[0])
    for row in rows:
        row["output_tokens"] = 1
        row["time_points"] = row["time_points"][:2]
    # The usage frame may still contribute a timestamp even for one generated token.
    rows[0]["time_points"].append(12.081)
    write_details(directory, rows)
    return directory, rows


def test_single_token_no_tpot(tmp_path, one_token):
    directory, _ = one_token
    result = parse(tmp_path, single_token=True)
    assert result == Result(79.6, None, 11.9, 12.081, directory)
    with pytest.raises(ValueError, match="TPOT"):
        parse(tmp_path)
    output = tmp_path / "aisbench_result.csv"
    append_legacy(output, result, Path("model"), 0, 1, 0)
    with output.open() as file:
        row = next(csv.DictReader(file))
    assert row["TTFT avg"] == "60.0"
    assert row["TPOT avg"] == row["TPOT SLO_P90"] == ""


@pytest.mark.parametrize(
    "change",
    [
        {"output_tokens": 0},
        {"output_tokens": 2},
        {"time_points": [1]},
        {"time_points": [2, 1]},
        {"time_points": [1, float("nan")]},
        {"success": False},
    ],
)
def test_single_token_still_validates_every_request(tmp_path, one_token, change):
    directory, rows = one_token
    rows[1].update(change)
    write_details(directory, rows)
    with pytest.raises(ValueError, match="request|Request"):
        parse(tmp_path, single_token=True)


def test_single_token_still_checks_ttft_count(tmp_path, one_token):
    directory, _ = one_token
    report = directory / "synthetic.csv"
    report.write_text(report.read_text().replace("79.6 ms,2", "79.6 ms,1"))
    with pytest.raises(ValueError, match="TTFT"):
        parse(tmp_path, single_token=True)


def test_legacy_csv_conversions_append_and_schema(tmp_path, report):
    directory, _ = report
    (directory / "synthetic.csv").write_text(
        CSV
        + """E2EL,total,124 ms,108 ms,140 ms,124 ms,132 ms,136.8 ms,139.68 ms,2
InputTokens,total,20.0,20.0,20.0,20.0,20.0,20.0,20.0,2
OutputTokens,total,3.0,3.0,3.0,3.0,3.0,3.0,3.0,2
PrefillTokenThroughput,total,375.0 token/s,250.0 token/s,500.0 token/s,375.0 token/s,437.5 token/s,475.0 token/s,497.5 token/s,2
"""
    )
    common = directory / "synthetic.json"
    common.write_text(
        json.dumps(
            json.loads(common.read_text())
            | {
                "Benchmark Duration": {"total": "240.0 ms"},
                "Request Throughput": {"total": "8.3333 req/s"},
                "Output Token Throughput": {"total": "25.0 token/s"},
                "Input Token Throughput": {"total": "166.6667 token/s"},
                "Total Token Throughput": {"total": "191.6667 token/s"},
            }
        )
    )
    result = parse(tmp_path)
    output = tmp_path / "aisbench_result.csv"
    for repeat in (0.5, 0.7):
        append_legacy(output, result, Path("/mnt/share/weight/Qwen3.8-27B"), 0.75, 2, repeat)
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    row = rows[0]
    assert row["model_name"] == "Qwen3.8-27B"
    datetime.strptime(row["current_time"], "%Y-%m-%d %H:%M:%S")
    assert rows[1]["repeat_rate"] == "0.7"
    expected = {
        "input_len": 20,
        "output_len": 3,
        "total_req": 2,
        "max_cc": 2,
        "cc": 1.2,
        "rr": 0.75,
        "repeat_rate": 0.5,
        "TTFT avg": 60,
        "TTFT P90": 76,
        "TPOT avg": 32,
        "TPOT SLO_P90": 33.6,
        "E2E_time": 0.24,
        "output_throughput": 25.0,
        "single_output_throughput": 12.5,
        "E2E_throughput": 191.6667,
        "single_E2E_throughput": 95.83335,
        "qps": 8.3333,
        "qpm": 499.998,
        "input_token_throughput": 166.6667,
        "prefill_token_throughput": 375,
        "E2EL avg": 124,
        "E2EL P90": 136.8,
    }
    assert list(row) == ["model_name", "current_time", *expected]
    assert {k: float(row[k]) for k in expected} == pytest.approx(expected)


def test_legacy_csv_rejects_wrong_units_and_header(tmp_path, report):
    directory, _ = report
    result = parse(tmp_path)
    output = tmp_path / "aisbench_result.csv"
    common = directory / "synthetic.json"
    original = common.read_text()
    common.write_text(json.dumps(json.loads(original) | {"Benchmark Duration": {"total": "1.5 s"}}))
    with pytest.raises(ValueError, match="ms"):
        append_legacy(output, result, Path("model"), 0, 1, 0)
    assert not output.exists()
    common.write_text(original)
    output.write_text("foo,bar\n")
    with pytest.raises(ValueError, match="columns"):
        append_legacy(output, result, Path("model"), 0, 1, 0)
    assert output.read_text() == "foo,bar\n"
