import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from benchmark import runner
from benchmark.native import Result
from benchmark.report import Report
from config import Settings


def test_redirected_output_keeps_logs_tables_and_traceback(tmp_path, capsys):
    raw = (
        b"[INFO] loading data\n"
        b"\033[?25l\033[?1049h\033[2J\033[1;1H\r50%|#### | 5/10 [00:04]\r100%|####| 10/10 [00:07]\n"
        b"\033[32mPerformance Results of task [vllm/synthetic]:\033[0m\n"
        b"Performance Parameters  Stage  Average\n"
        b"\r\033[33mTTFT\033[0m  total  88 ms\033[?1049l\n"
        b"[ERROR] broken\nTraceback (most recent call last):\nValueError: problem\n"
    )
    code = f"import sys; sys.stdout.buffer.write({raw!r}); sys.exit(1)"
    work = tmp_path / "trial"
    with pytest.raises(RuntimeError, match="aisbench.log"):
        runner.execute([sys.executable, "-c", code], work, "127.0.0.1", warmup=False)
    assert (work / "aisbench.log").read_bytes() == raw
    terminal = capsys.readouterr().out
    assert not any(noise in terminal for noise in ("\r", "\033", "100%", "####"))
    assert "[INFO] loading data" in terminal
    assert "TTFT  total  88 ms" in terminal
    assert "ValueError: problem" in terminal


def test_live_terminal_forwards_progress_before_newline(tmp_path, monkeypatch):
    terminal = tmp_path / "terminal"
    work = tmp_path / "warmup"
    frame = b"[INFO] loading data\n\rProgress: 50%|#####     | 1/2\x1b[A"
    finish = b"\rProgress: 100%|##########| 2/2\n"
    code = f"""
from pathlib import Path
import os, sys, time
assert os.environ['TERM'] == 'xterm-256color'
assert 'TQDM_DISABLE' not in os.environ and 'NO_COLOR' not in os.environ
sys.stderr.buffer.write({frame!r})
sys.stderr.buffer.flush()
deadline = time.monotonic() + 5
while Path({str(terminal)!r}).read_bytes() != {frame!r}:
    assert time.monotonic() < deadline, 'progress did not reach the terminal before newline'
    time.sleep(0.01)
sys.stdout.buffer.write({finish!r})
"""
    with terminal.open("w") as stream, monkeypatch.context() as env:
        env.setattr(stream, "isatty", lambda: True)
        env.setattr(sys, "stdout", stream)
        env.setenv("TERM", "xterm-256color")
        env.delenv("TQDM_DISABLE", raising=False)
        env.delenv("NO_COLOR", raising=False)
        runner.execute([sys.executable, "-c", code], work, "localhost", warmup=True, output=tmp_path)
    assert terminal.read_bytes() == (work / "aisbench.log").read_bytes() == frame + finish
    assert (tmp_path / "aisbench_all.log").read_bytes().endswith(frame + finish)


def test_redaction_across_progress_frames():
    chunks = [b"\rstart ", b"key-", b"key", b"-key-key-ke", b"y-key\n", b"ke"]
    expected = b"".join(chunks).replace(b"key-key", b"<redacted>")
    assert b"".join(runner._redact(chunks, b"key-key")) == expected
    assert list(runner._redact(chunks, b"")) == chunks


def test_benchmark_interrupt_only_stops_benchmark_group(tmp_path):
    # The separate session simulates pressing Ctrl+C in the benchmark terminal.
    work = tmp_path / "trial"
    child = """
import subprocess, sys, time
p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
print(p.pid, flush=True)
time.sleep(30)
"""
    parent = f"""
from benchmark.runner import execute
import sys
from pathlib import Path
try:
    execute([sys.executable,'-u','-c',{child!r}],Path({str(work)!r}),'localhost',warmup=False)
except KeyboardInterrupt:
    sys.exit(130)
"""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    proc = subprocess.Popen([sys.executable, "-c", parent], start_new_session=True)
    try:
        path = work / "aisbench.log"
        deadline = time.monotonic() + 8
        while not path.is_file() or not path.read_bytes().strip():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        pid = int(path.read_text())
        os.killpg(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=8) == 130
        while True:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().split()[2]
            except FileNotFoundError:
                break
            if state == "Z":
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert other.poll() is None
    finally:
        for p in (other, proc):
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=3)


@pytest.mark.parametrize("split", [True, False])
def test_native_arguments_and_isolation(tmp_path, split):
    cfg = Settings(pd_split=split)

    def args(config, warmups):
        cmd = runner.command(config, tmp_path, 8, 32, warmups)
        assert cmd[0] == sys.executable and "ais_bench.benchmark.cli.main" in cmd
        assert cmd[cmd.index("--retry") + 1] == "1"
        assert cmd[cmd.index("--num-prompts") + 1] == "32"
        assert cmd[cmd.index("--datasets") + 1] == "replay_tokenid"
        assert not {
            "--stream",
            "--no-use-timestamp",
            "--tokenid-config-request-size",
            "--tokenid-config-prefix-len",
            "--request-count",
        }.intersection(cmd)
        assert cmd[cmd.index("--num-warmups") + 1] == str(warmups)
        return json.loads(cmd[cmd.index("--generation-kwargs") + 1])

    assert args(cfg, 0)["cache_salt"] != args(cfg, 0)["cache_salt"]
    assert "cache_salt" not in args(replace(cfg, warmup_mode="native"), 10)


def test_reject_peak_larger_than_client_concurrency(tmp_path):
    cfg = Settings(work_dir=tmp_path, ttft_ms=100, tpot_ms=30)
    report = Report(cfg, tmp_path, tmp_path, {})
    result = Result(40, 10, 1, 2, report.directory / "first")
    with pytest.raises(RuntimeError, match="other traffic"):
        report.record(4, 1, 16, result, {"fused": {"running_peak": 5}})
    assert not report.rows


def test_report_limits_equality_and_no_match(tmp_path, capsys):
    cfg = Settings(work_dir=tmp_path, ttft_ms=100, tpot_ms=30, max_batch_size=8)
    report = Report(cfg, tmp_path, tmp_path, {})
    stats = {"fused": {"running_peak": 4, "running_mean": 3.5, "samples": 3, "waiting_peak": 4}}
    exact = Result(100, 30, 1, 2, report.directory / "first")
    assert report.record(8, 1, 32, exact, stats) == 4
    assert report.record(8, 2, 32, replace(exact, tpot_ms=30.01), stats) is None
    assert report.record(7, 1, 28, replace(exact, ttft_ms=100.01), stats) is None
    report.finish(None)
    data = json.loads((report.directory / "summary.json").read_text())
    assert data["status"] == "no_match"
    assert data["max_running_batch_size"] is None and not data["upper_bound_passed"]
    with (report.directory / "summary.csv").open() as f:
        assert [r["passed"] for r in csv.DictReader(f)] == ["True", "False", "False"]
    assert "Maximum observed" not in capsys.readouterr().out


def test_authenticated_command_and_config_keep_secret_out_of_files(tmp_path):
    cfg = Settings(
        work_dir=tmp_path,
        api_key="private-value",
        url="http://host:1030",
        dataset_type="normal",
        enable_think=True,
        request_rate=3,
    )
    cmd = runner.command(cfg, tmp_path, 4, 12, 0)
    assert cmd[cmd.index("--datasets") + 1] == "gsm8k_gen_0_shot_cot_str_perf"
    assert "--request-count" not in cmd and "--tokenid-config-prefix-len" not in cmd
    assert cmd[cmd.index("--url") + 1] == cfg.url
    assert cmd[cmd.index("--request-rate") + 1] == "3"
    assert json.loads(cmd[cmd.index("--generation-kwargs") + 1])["chat_template_kwargs"]["enable_thinking"]
    assert cfg.api_key not in repr(cmd)
    report = Report(cfg, tmp_path, tmp_path, {})
    assert cfg.api_key not in (report.directory / "config.json").read_text()
    source = tmp_path / "source.jsonl"
    source.write_text("input")
    code = """import os
from pathlib import Path
cache = Path(os.environ['AIS_BENCH_DATASETS_CACHE'])/'ais_bench/datasets/gsm8k'
assert (cache/'test.jsonl').read_text() == 'input'
assert (cache/'train.jsonl').read_text() == ''
print('Performance Results of task')
print(os.environ['AISBENCH_API_KEY'])
"""
    for stage in ("warmup", "main"):
        runner.execute(
            [sys.executable, "-c", code],
            report.directory / stage,
            "host",
            dataset=source,
            api_key=cfg.api_key,
            output=report.directory,
            warmup=stage == "warmup",
        )
    assert (report.directory / "aisbench.log").resolve() == report.directory / "main/aisbench.log"
    combined = (report.directory / "aisbench_all.log").read_text()
    assert cfg.api_key not in combined and combined.count("<redacted>") == 2


def test_full_search_reuses_snapshot_across_concurrencies(tmp_path, monkeypatch):
    from aisbench_test import validate
    from benchmark.datasets import Dataset

    (tmp_path / "tokenizer_config.json").touch()
    cfg = validate(
        Settings(
            work_dir=tmp_path,
            path=tmp_path,
            ttft_ms=100,
            tpot_ms=10,
            search="full",
            cooldown=0,
            concurrency=3,
            dataset_type="prefix_cache",
            prefix_test=True,
            dp=2,
            prefix_num=2,
            request_rate=7,
            warmup_mode="native",
            warmup_output_len=0,
        )
    )
    data = Dataset(tmp_path / "full", tmp_path / "prefix", 12, 4, 0.5)
    snapshots = []
    calls = []

    def prepare(settings, directory):
        snapshots.append(directory)
        return data

    class Sampler:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def save(self, path):
            pass

        def preflight(self, *, wait_for_idle=False):
            pass

        def summarize(self, start, end):
            return {"fused": {"running_peak": calls[-1][0], "waiting_peak": 0}}

    def execute(cmd, work, host, *, dataset, warmup, **kwargs):
        work.mkdir()

        def arg(flag):
            return cmd[cmd.index("--" + flag) + 1]

        assert int(arg("num-warmups")) == 0
        assert int(arg("max-out-len")) == cfg.output_len
        assert float(arg("request-rate")) == (0 if warmup else cfg.request_rate)
        gen = json.loads(arg("generation-kwargs"))
        calls.append((int(arg("batch-size")), int(arg("num-prompts")), dataset, gen["cache_salt"]))

    monkeypatch.setattr(runner, "Sampler", Sampler)
    monkeypatch.setattr(runner, "find_spec", lambda _: True)
    monkeypatch.setattr(runner, "prepare", prepare)
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(runner, "cache_snapshot", lambda *a: {"fused": {}})
    monkeypatch.setattr(runner, "check_model", lambda *a: None)
    monkeypatch.setattr(runner, "append_legacy", lambda *a: None)
    monkeypatch.setattr(runner, "read_result", lambda work, **kwargs: Result(12, 4, 1, 2, work))
    assert runner.run(cfg) == 0
    assert len(snapshots) == 1
    assert [item[0] for item in calls[1::2]] == [3, 2, 1, 3]
    assert len({item[-1] for item in calls}) == 4
    for warm, full in zip(calls[::2], calls[1::2]):
        assert warm[:3] == (2, 4, data.warmup)
        assert full[1:3] == (12, data.full)
        assert warm[-1] == full[-1]
    result = json.loads((snapshots[0] / "summary.json").read_text())
    assert result["max_running_batch_size"] == result["client_batch_size"] == 3


def test_cli_error_is_visible_even_during_warmup(tmp_path, capsys):
    message = "main.py: error: unrecognized arguments: --stream --request-count 1"
    cmd = [sys.executable, "-c", f"import sys; print({message!r}, file=sys.stderr); sys.exit(2)"]
    with pytest.raises(RuntimeError, match="exited with 2"):
        runner.execute(cmd, tmp_path / "warmup", "localhost", warmup=True)
    assert message in capsys.readouterr().out


LIMITS = ["--ttft-ms", "1000", "--tpot-ms", "15"]


@pytest.mark.parametrize(
    "limits, counts",
    [
        ([], [120]),
        (["--repeat", "2"], [120, 120]),
        (LIMITS, [120, 120]),
        (LIMITS + ["--no-early-stop"], [120, 120]),
        (LIMITS + ["--quick-confirm"], [120, 64]),
    ],
)
def test_formal_requests_for_reference_cli(tmp_path, monkeypatch, limits, counts):
    from unittest.mock import MagicMock

    from aisbench_test import parse_args

    (tmp_path / "tokenizer_config.json").touch()
    cfg = parse_args(
        [
            "--dataset",
            "none",
            "--input_len",
            "3072",
            "--output_len",
            "100",
            "--data_num",
            "120",
            "--concurrency",
            "32",
            "--request_rate",
            "0",
            *limits,
            "--work-dir",
            str(tmp_path),
            "--path",
            str(tmp_path),
            "--cooldown",
            "0",
        ]
    )
    assert cfg.num_warmups == 0
    monkeypatch.setattr(runner, "find_spec", lambda _: True)
    monkeypatch.setattr(runner, "check_model", lambda *a: None)
    monkeypatch.setattr(runner, "cache_snapshot", lambda *a: {"fused": {}})
    monkeypatch.setattr(runner, "append_legacy", lambda *a: None)
    sampler = MagicMock()
    sampler.return_value.summarize.return_value = {"fused": {"running_peak": 1, "waiting_peak": 0}}
    monkeypatch.setattr(runner, "Sampler", sampler)
    monkeypatch.setattr(runner, "read_result", lambda work, **kw: Result(10, 5, 1, 2, work))
    batches = []

    def execute(cmd, work, host, *, tokenid, warmup, **kwargs):
        assert not warmup and work.name == "aisbench"
        assert cmd[cmd.index("--num-warmups") + 1] == "0"
        count = counts[len(batches)]
        monitor = kwargs["monitor"]
        if cfg.searching and batches and cfg.early_stop:
            assert monitor.count == count
        else:
            assert monitor is None
        assert cmd[cmd.index("--num-prompts") + 1] == str(count)
        assert cmd[cmd.index("--max-out-len") + 1] == "100"
        assert cmd[cmd.index("--models") + 1] == "vllm_api_stream_chat"
        assert tokenid == {"RequestCount": count, "TokenIdConfig": {"RequestSize": 3072, "PrefixLen": 0}}
        runner.write_tokenid_config(work, tokenid, authenticated=False)
        settings = Path(cmd[cmd.index("--config-dir") + 1]) / "datasets/replay_tokenid.py"
        assert "synthetic_gen_tokenid" in settings.read_text()
        batches.append(int(cmd[cmd.index("--batch-size") + 1]))

    monkeypatch.setattr(runner, "execute", execute)
    assert runner.run(cfg) == 0
    summary = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert len(batches) == len(summary["rounds"])
    assert batches == [32] * len(counts)
    assert [row["requests"] for row in summary["rounds"]] == counts
    assert [row["quick_confirm"] for row in summary["rounds"]] == [n < 120 for n in counts]
