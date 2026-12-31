import io
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from aisbench_test import STATS
from benchmark.confirmation import ConfirmationMonitor, EarlyStop, lower_bound_ms
from benchmark.runner import execute
from config import Settings


@pytest.mark.parametrize("stat", STATS)
def test_optimistic_bound_matches_zero_padded_native_statistics(stat):
    rng = np.random.default_rng(192)
    for n in (2, 5, 7, 32, 101, 120):
        samples = rng.uniform(0.001, 0.4, n)
        for done in range(1, n):
            optimistic = np.pad(samples[:done], (0, n - done))
            if stat in ("Average", "Min", "Max"):
                value = getattr(np, stat.lower())(optimistic)
            else:
                value = np.percentile(optimistic, 50 if stat == "Median" else int(stat[1:]))
            native = round(round(float(value), 4) * 1000, 4)
            assert lower_bound_ms(list(samples[:done]), n, stat) == native


@pytest.fixture
def tmp_details(tmp_path):
    path = tmp_path / "20261231_101010/performances/vllm-api-stream-chat/tmp/tmp_first.jsonl"
    path.parent.mkdir(parents=True)
    return path


def request(index, **overrides):
    item = dict(id=index, success=True, output_tokens=3, time_points=[10, 10.2, 10.28])
    return json.dumps(item | overrides) + "\n"


def test_optimistic_average_and_split_line(tmp_path, tmp_details):
    cfg = Settings(ttft_ms=100, tpot_ms=25)
    monitor = ConfirmationMonitor(tmp_path, cfg, 4)
    tmp_details.write_text(request(2) + request(0) + request(1)[:-1])
    # Current mean 200 ms, optimistic mean exactly at the limit, so continue.
    monitor.check()
    monitor.check()
    assert monitor.seen == {0, 2}
    with tmp_details.open("a") as file:
        file.write("\n")
    with pytest.raises(EarlyStop) as caught:
        monitor.check()
    assert caught.value == EarlyStop(3, "TTFT", "Average", 150, 100)


def test_seconds_rounding_can_keep_request_eligible(tmp_path, tmp_details):
    cfg = Settings(ttft_ms=100, tpot_ms=15, tpot_stat="Max")
    tmp_details.write_text(request(0, time_points=[0, 0.02, 0.050098]))
    ConfirmationMonitor(tmp_path, cfg, 2).check()
    tmp_details.write_text(request(0, time_points=[0, 0.02, 0.050102]))
    with pytest.raises(EarlyStop) as caught:
        ConfirmationMonitor(tmp_path, cfg, 2).check()
    assert caught.value == EarlyStop(1, "TPOT", "Max", 15.1, 15)


def test_multiple_live_workers_and_partial_sqlite(tmp_path, tmp_details):
    monitor = ConfirmationMonitor(tmp_path, Settings(ttft_ms=9000, tpot_ms=15), 4)
    for index, name in enumerate(("first", "second")):
        path = tmp_details.with_name("tmp_" + name + ".jsonl")
        path.write_text(request(index, db_name=name + ".db", time_points={"__db_ref__": 1}))
        monitor.check()
        assert not path.with_suffix(".db").exists()
        data = io.BytesIO()
        np.save(data, [10, 10.2, 10.28], allow_pickle=False)
        with closing(sqlite3.connect(path.with_suffix(".db"))) as db, db:
            db.execute("CREATE TABLE numpy_store (id INTEGER PRIMARY KEY, arr_blob BLOB NOT NULL)")
            db.execute("INSERT INTO numpy_store VALUES (1, ?)", (data.getvalue(),))
    with pytest.raises(EarlyStop) as caught:
        monitor.check()
    assert caught.value == EarlyStop(2, "TPOT", "Average", 20, 15)


@pytest.mark.parametrize(
    "text",
    [
        request(0) + request(1),
        request(0) + request(0),
        request(0) + "invalid json\n",
        request(0) + request(1, success=False),
        request(0, output_tokens=None),
        request(0, time_points=[1, 0, 1]),
        request(0, time_points={"__db_ref__": 1}, db_name="../unrelated.db"),
    ],
)
def test_complete_or_invalid_records_defer_to_native_validation(tmp_path, tmp_details, text):
    monitor = ConfirmationMonitor(tmp_path, Settings(ttft_ms=1, tpot_ms=1), 2)
    tmp_details.write_text(text)
    monitor.check()
    monitor.check()


def test_silent_process_is_stopped_and_logs_preserved(tmp_path):
    work = tmp_path / "retest"
    cfg = Settings(ttft_ms=1, tpot_ms=1)
    monitor = ConfirmationMonitor(work, replace(cfg, ttft_stat="Max"), 6)
    program = f"""
from pathlib import Path
import time
print("starting", flush=True)
path = Path("trial/performances/model/tmp/tmp_worker.jsonl")
path.parent.mkdir(parents=True)
path.write_text({request(0)!r})
time.sleep(5)
"""
    with pytest.raises(EarlyStop):
        execute([sys.executable, "-c", program], work, "localhost", warmup=False, monitor=monitor)
    assert (work / "aisbench.log").read_text() == "starting\n"
