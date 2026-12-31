"""Run the installed AISBench CLI in its own process group and monitor vLLM."""

import json
import os
import re
import secrets
import selectors
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import suppress
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from config import Settings

from .confirmation import ConfirmationMonitor, EarlyStop
from .datasets import SOURCE, prepare
from .legacy import append_legacy
from .metrics import Sampler, cache_delta, cache_snapshot, check_model, print_cache
from .native import Result, read_result
from .report import Report, write_json
from .search import search

ROOT = Path(__file__).resolve().parents[1]

# Strip terminal controls only when the caller redirects output.
_ESCAPE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[()][A-Za-z0-9]|[@-Z\\-_])")
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean_line(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    # tqdm can emit many carriage-return frames before a newline.
    line = _CONTROLS.sub("", _ESCAPE.sub("", text.rsplit("\r", 1)[-1])).rstrip()
    if "Can't set cursor because of" in line or re.search(r"\d+%\|.*\|\s*\d+/", line):
        return ""
    return line


def _redact(chunks: Iterable[bytes], secret: bytes) -> Iterator[bytes]:
    """Forward each frame immediately except for a possible partial key at its end."""
    if not secret:
        yield from chunks
        return
    pending = b""
    for chunk in chunks:
        parts = (pending + chunk).split(secret)
        tail = parts[-1]
        size = min(len(secret) - 1, len(tail))
        while size and not tail.endswith(secret[:size]):
            size -= 1
        pending = tail[-size:] if size else b""
        if size:
            parts[-1] = tail[:-size]
        yield b"<redacted>".join(parts)
    if pending:
        yield pending


def _output(process, monitor: ConfirmationMonitor | None, interactive: bool) -> Iterator[bytes]:
    pipe = process.stdout
    if monitor is None:
        yield from iter(lambda: pipe.read1(65536), b"") if interactive else iter(pipe)
        return

    # Check the local files even when the CLI is silent or drawing an unterminated bar.
    pending = b""
    with selectors.DefaultSelector() as selector:
        selector.register(pipe, selectors.EVENT_READ)
        deadline = time.monotonic() + 0.25
        while True:
            if time.monotonic() >= deadline:
                if process.poll() is None:
                    monitor.check()
                deadline = time.monotonic() + 0.25
            if not selector.select(max(0, deadline - time.monotonic())):
                continue
            chunk = pipe.read1(65536)
            if not chunk:
                if pending:
                    yield pending
                return
            if interactive:
                yield chunk
            else:
                # Redirected output still goes through the per-line ANSI filter.
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    yield line + b"\n"


def execute(
    command: list[str],
    work: Path,
    host: str,
    *,
    warmup: bool,
    dataset: Path | None = None,
    api_key: str = "",
    output: Path | None = None,
    tokenid: dict | None = None,
    monitor: ConfirmationMonitor | None = None,
) -> None:
    work.mkdir(parents=True, exist_ok=False)
    log_path = work / "aisbench.log"
    env = os.environ.copy()
    if api_key:
        env["AISBENCH_API_KEY"] = api_key
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if tokenid is not None:
        write_tokenid_config(work, tokenid, authenticated=bool(api_key))
    if dataset:
        # The installed GSM8K loader expects both files, even for zero-shot inference.
        cache = work / "cache"
        gsm = cache / "ais_bench" / "datasets" / "gsm8k"
        gsm.mkdir(parents=True)
        (gsm / "train.jsonl").touch()
        (gsm / "test.jsonl").symlink_to(dataset.resolve())
        env["AIS_BENCH_DATASETS_CACHE"] = str(cache)
    env["no_proxy"] = env["NO_PROXY"] = ",".join(
        filter(None, (host, env.get("no_proxy"), env.get("NO_PROXY")))
    )
    interactive = sys.stdout.isatty()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    if not interactive:
        env.update(TERM="dumb", NO_COLOR="1", TQDM_DISABLE="1")
    if output:
        latest = output / "aisbench.log"
        latest.unlink(missing_ok=True)
        latest.symlink_to(log_path.relative_to(output))
    with (
        log_path.open("wb") as log,
        (output / "aisbench_all.log" if output else Path(os.devnull)).open("ab") as combined,
    ):
        if output:
            combined.write(f"\n====== {work.relative_to(output)} ======\n".encode())
        process = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            sys.stdout.flush()
            with process.stdout:
                chunks = _output(process, monitor, interactive)
                for raw in _redact(chunks, api_key.encode()):
                    combined.write(raw)
                    combined.flush()
                    log.write(raw)
                    log.flush()
                    if interactive:
                        sys.stdout.buffer.write(raw)
                        sys.stdout.buffer.flush()
                    elif line := clean_line(raw):
                        print(line, flush=True)
            if process.wait():
                stage = "预热" if warmup else "正式压测"
                raise RuntimeError(f"AISBench exited with {process.returncode} ({stage}). See {log_path}")
        except BaseException:
            # This session only contains the benchmark and its local workers.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=3)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise


def write_tokenid_config(work: Path, tokenid: dict, *, authenticated: bool) -> None:
    """Use the installed native dataset without relying on newer CLI overrides."""
    directory = work / "client_configs"
    (directory / "datasets").mkdir(parents=True)
    # MMEngine loads the native reader, tokenizer and inferencer via read_base.
    (directory / "datasets/replay_tokenid.py").write_text(
        "from mmengine.config import read_base\n"
        "with read_base():\n"
        "    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_tokenid import synthetic_datasets\n"
        f"synthetic_datasets[0]['config'].update({tokenid!r})\n",
        encoding="utf-8",
    )
    if authenticated:
        (directory / "models").mkdir()
        shutil.copyfile(ROOT / "client_configs/models/replay_auth.py", directory / "models/replay_auth.py")


def command(
    cfg: Settings, work: Path, batch: int, count: int, warmups: int, *, salt: str | None = None
) -> list[str]:
    synthetic = cfg.dataset_type == "synthetic"
    generation = {"temperature": 0.01 if synthetic else 0, "ignore_eos": True}
    if salt or cfg.warmup_mode == "isolated":
        generation["cache_salt"] = salt or secrets.token_urlsafe(32)
    if cfg.enable_think:
        generation["chat_template_kwargs"] = {"enable_thinking": True}
    # fmt: off
    args = [
        sys.executable, "-u", "-m", "ais_bench.benchmark.cli.main",
        "--mode", "perf", "--summarizer", "default_perf", "--debug",
        "--models", "replay_auth" if cfg.api_key else "vllm_api_stream_chat",
        "--datasets", "replay_tokenid" if synthetic else "gsm8k_gen_0_shot_cot_str_perf",
        "--request-rate", str(cfg.request_rate), "--retry", "1",
        "--host-ip", cfg.host_ip, "--host-port", str(cfg.host_port),
        "--model-name", cfg.model_name, "--path", str(cfg.path), "--work-dir", str(work),
        "--max-out-len", str(cfg.output_len), "--generation-kwargs", json.dumps(generation),
        "--batch-size", str(batch), "--num-prompts", str(count), "--num-warmups", str(warmups),
    ]
    # fmt: on
    if cfg.url:
        args.extend(["--url", cfg.url])
    if synthetic or cfg.api_key:
        args.extend(["--config-dir", str((work if synthetic else ROOT) / "client_configs")])
    return args


def run(cfg: Settings) -> int:
    if find_spec("ais_bench") is None:
        raise RuntimeError(
            f"当前解释器 {sys.executable} 找不到 AISBench，请切换到已安装 AISBench 的 vLLM 环境"
        )
    if not cfg.path.is_dir() or not next(cfg.path.rglob("tokenizer_config.json"), None):
        raise ValueError(f"请用 --path 指定含 tokenizer_config.json 的本地模型目录，当前为 {cfg.path}")
    if cfg.work_dir.is_relative_to(SOURCE.parent):
        raise ValueError("请将输出目录放在 reference 之外")
    host = urlsplit(cfg.base_url).hostname
    check_model(cfg.base_url, cfg.model_name, cfg.api_key)
    endpoints = {"fused": cfg.base_url}
    if cfg.pd_split:
        endpoints = {
            "prefill": f"http://{cfg.prefill_host or host}:{cfg.prefill_port}",
            "decode": f"http://{cfg.decode_host or host}:{cfg.decode_port}",
        }
    report = Report(cfg, ROOT, SOURCE, endpoints)
    attempts = Counter()
    first_pass: dict[int, Result] = {}

    def snapshot():
        return cache_snapshot(endpoints, cfg.model_name, cfg.pod_info, cfg.api_key)

    def invoke(work, stage, size, count, source, *, warmup, salt=None, monitor=None):
        native = not warmup and not stage.prefix_test and stage.warmup_mode == "native"
        args = command(stage, work, size, count, stage.num_warmups if native else 0, salt=salt)
        tokenid = None
        if stage.dataset_type == "synthetic":
            tokenid = dict(
                RequestCount=count,
                TokenIdConfig=dict(RequestSize=stage.input_len, PrefixLen=stage.prefix_len),
            )
        before = snapshot()
        execute(
            args,
            work,
            host,
            warmup=warmup,
            dataset=source,
            api_key=stage.api_key,
            output=report.directory,
            tokenid=tokenid,
            monitor=monitor,
        )
        after = snapshot()
        delta = cache_delta(before, after)
        write_json(work / "cache.json", {"before": before, "after": after, "delta": delta})
        if stage.dataset_type == "prefix_cache" or stage.prefix_len:
            print_cache(delta)
        result = read_result(
            work,
            requests=count,
            batch_size=size,
            ttft_stat=cfg.ttft_stat,
            tpot_stat=cfg.tpot_stat,
            single_token=stage.output_len == 1,
        )
        return result, delta

    def probe(batch: int) -> int | None:
        if attempts:
            time.sleep(cfg.cooldown)
        attempts[batch] += 1
        trial = report.directory / f"bs_{batch}_run_{attempts[batch]}"
        trial.mkdir()
        full_count = data.count if data else (cfg.num_prompts or 4 * batch)
        count = full_count
        monitor = None
        if cfg.searching and attempts[batch] == 2:
            first = first_pass[batch]
            count = cfg.confirmation_count(batch, full_count, first.ttft_ms, first.tpot_ms)
            if cfg.early_stop:
                monitor = ConfirmationMonitor(trial / "aisbench", cfg, count)
        source = data.full if data else None
        title = f"[BS {batch} · 第 {attempts[batch]} 轮]"
        sampler = Sampler(endpoints, cfg.model_name, cfg.interval_ms, cfg.api_key)
        sampler.preflight(wait_for_idle=bool(report.rows and report.rows[-1]["early_stopped"]))
        salt = None
        if cfg.prefix_test:
            n = data.warmup_count
            size = min(n, cfg.prefix_num if cfg.dp == 1 else cfg.dp)
            length = cfg.warmup_output_len if cfg.warmup_output_len > 0 else cfg.output_len
            stage = replace(cfg, output_len=length, request_rate=0)
            # The prefix provider and consumer share an isolated cache namespace within this trial.
            salt = secrets.token_urlsafe(32)
            print(f"{title} 前缀测试预热 {n} 条，输出 {length} token", flush=True)
            invoke(trial / "warmup", stage, size, n, data.warmup, warmup=True, salt=salt)
            sampler.preflight()
        elif cfg.warmup_mode == "isolated" and cfg.num_warmups:
            n = min(cfg.num_warmups, count) if data else cfg.num_warmups
            print(f"{title} 独立预热 {n} 条", flush=True)
            invoke(trial / "warmup", cfg, min(batch, n), n, source, warmup=True)
            sampler.preflight()
        quick = count < full_count
        phase = f"快速复测 {count}/{full_count}" if quick else f"正式压测 {count}"
        print(f"{title} {phase} 条，日志 {trial / 'aisbench/aisbench.log'}", flush=True)
        try:
            with sampler:
                result, cache = invoke(
                    trial / "aisbench", cfg, batch, count, source, warmup=False, salt=salt, monitor=monitor
                )
        except EarlyStop as stop:
            report.record_stop(batch, count, stop, quick=quick)
            print(
                f"\n{title} 提前停止 · FAIL · 已确认 {stop.completed_requests}/{count} 条，"
                f"{stop.metric} ({stop.statistic}) 全程下界 {stop.lower_bound_ms:g} ms"
                f" > {stop.limit_ms:g} ms，保留部分日志，未生成完整报告。",
                flush=True,
            )
            return None
        finally:
            sampler.save(trial / "metrics.jsonl")
        try:
            stats = sampler.summarize(result.start, result.end)
        except RuntimeError as exc:
            if cfg.searching:
                raise
            print(f"警告，固定并发未取得有效运行峰值，{exc}")
            stats = {role: {"running_peak": None, "waiting_peak": None} for role in endpoints}
        for role, values in stats.items():
            for tier, name in (("hbm", "prefix_cache"), ("external", "external_prefix_cache")):
                counters = cache[role][tier]
                for metric in ("queries", "hits", "hit_rate"):
                    values[f"{name}_{metric}"] = counters[metric] if counters else None
        peak = report.record(batch, attempts[batch], count, result, stats, quick=quick)
        if cfg.searching and peak and attempts[batch] == 1:
            first_pass[batch] = result
        append_legacy(
            report.directory / "aisbench_result.csv",
            result,
            cfg.path,
            cfg.request_rate,
            cfg.npu_num,
            data.repeat_rate if data else cfg.prefix_len / cfg.input_len,
        )
        status = ("PASS" if peak else "FAIL") if cfg.searching else "完成"
        tpot = f"{result.tpot_ms:g} ms" if result.tpot_ms is not None else "N/A"
        running = stats[report.role]["running_peak"]
        print(
            f"{title} {status} · running {running if running is not None else 'N/A'} · "
            f"TTFT {result.ttft_ms:g} ms · TPOT {tpot}",
            flush=True,
        )
        return peak

    try:
        data = prepare(cfg, report.directory) if cfg.dataset_type != "synthetic" else None
        if data:
            print(f"GSM8K 正式数据 {data.count} 条，全部轮次复用 {data.full}", flush=True)
        winner = None
        if cfg.searching:
            winner = search(cfg.min_batch_size, cfg.max_batch_size, cfg.search, probe)
        else:
            for _ in range(cfg.repeat):
                probe(cfg.concurrency)
    except KeyboardInterrupt:
        report.save("interrupted")
        raise
    except Exception as exc:
        report.save("error", error=str(exc))
        raise
    report.finish(winner)
    return 0 if winner or not cfg.searching else 2
