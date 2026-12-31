"""Append each measured round to the experiment report without editing native results."""

import csv
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from config import Settings

from .confirmation import EarlyStop
from .native import Result


def revision(root: Path) -> str:
    if not (root / ".git").exists():
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


class Report:
    def __init__(self, cfg: Settings, root: Path, source: Path, endpoints: dict[str, str]):
        self.cfg = cfg
        self.role = "decode" if cfg.pd_split else "fused"
        self.mode = "pd_split" if cfg.pd_split else "pd_fusion"
        sha = revision(root)
        self.directory = cfg.work_dir / self.mode / f"{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_{sha[:12]}"
        self.directory.mkdir(parents=True)
        self.rows = []
        try:
            client_version = version("ais-bench-benchmark")
        except PackageNotFoundError:
            client_version = "unknown"
        metadata = asdict(cfg)
        metadata.pop("api_key")
        write_json(
            self.directory / "config.json",
            {
                **metadata,
                "benchmark_commit": sha,
                "generator_commit": revision(source),
                "aisbench_version": client_version,
                "metrics_endpoints": endpoints,
            },
        )
        print(f"AISBench {self.mode} · {cfg.model_name} · {self.directory}", flush=True)

    def record(
        self, batch: int, attempt: int, count: int, result: Result, stats: dict, *, quick=False
    ) -> int | None:
        passed = None
        if self.cfg.searching:
            passed = result.ttft_ms <= self.cfg.ttft_ms and result.tpot_ms <= self.cfg.tpot_ms
        running = stats[self.role]["running_peak"]
        for role, values in stats.items():
            if values["running_peak"] is not None and values["running_peak"] > batch:
                raise RuntimeError(
                    f"{role} running peak {values['running_peak']} exceeds client batch {batch}. "
                    "Check for other traffic on this service"
                )
        row = {
            "client_batch_size": batch,
            "attempt": attempt,
            "requests": count,
            "completed_requests": count,
            "quick_confirm": quick,
            "early_stopped": False,
            "running_peak": running,
            "waiting_peak": stats[self.role]["waiting_peak"],
            "ttft_ms": result.ttft_ms,
            "tpot_ms": result.tpot_ms,
            "passed": passed,
            "start": result.start,
            "end": result.end,
            "native_report": str(result.directory.relative_to(self.directory)),
        }
        for role, values in stats.items():
            row.update({f"{role}_{key}": value for key, value in values.items()})
        self.rows.append(row)
        self.save("running")
        return running if passed else None

    def record_stop(self, batch: int, count: int, stop: EarlyStop, *, quick: bool):
        # No native report exists for an interrupted confirmation. Keep bounds
        # separate from latencies so a partial result cannot enter the ranking.
        self.rows.append(
            {
                "client_batch_size": batch,
                "attempt": 2,
                "requests": count,
                "quick_confirm": quick,
                "early_stopped": True,
                "passed": False,
                "running_peak": None,
                "waiting_peak": None,
                "ttft_ms": None,
                "tpot_ms": None,
                "start": None,
                "end": None,
                "native_report": None,
                **asdict(stop),
            }
        )
        self.save("running")

    def upper_bound_passed(self):
        return sum(r["passed"] and r["client_batch_size"] == self.cfg.max_batch_size for r in self.rows) == 2

    def save(self, status: str, winner=None, error=None):
        client, peak = winner or (None, None)
        write_json(
            self.directory / "summary.json",
            {
                "status": status,
                "mode": self.mode,
                "error": error,
                "max_running_batch_size": peak,
                "client_batch_size": client,
                "upper_bound_passed": winner is not None and self.upper_bound_passed(),
                "rounds": self.rows,
            },
        )
        if self.rows:
            fields = dict.fromkeys(key for row in self.rows for key in row)
            with (self.directory / "summary.csv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(fields))
                writer.writeheader()
                writer.writerows(self.rows)

    def finish(self, winner):
        if not self.cfg.searching:
            self.save("completed")
            print(f"固定并发 {self.cfg.concurrency}，完成 {len(self.rows)} 轮。报告保存在 {self.directory}")
            return
        self.save("passed" if winner else "no_match", winner=winner)
        cfg = self.cfg
        warmup = "prefix_test" if cfg.prefix_test else (cfg.warmup_mode if cfg.num_warmups else "无预热")
        print("\n========== AISBench Search Summary ==========")
        print(f"{self.mode} · {cfg.model_name} · {cfg.dataset_type} · {warmup}")
        print(f"TTFT ({cfg.ttft_stat}) <= {cfg.ttft_ms:g} ms    TPOT ({cfg.tpot_stat}) <= {cfg.tpot_ms:g} ms")
        print(
            f"{cfg.search} · client BS {cfg.min_batch_size}–{cfg.max_batch_size} · sampling {cfg.interval_ms} ms"
        )
        header = "Prefill  Decode" if cfg.pd_split else "Running"
        print(f"Client BS  Run  Requests  {header}  Waiting   TTFT(ms)   TPOT(ms)  Result")
        for row in self.rows:
            label = f"{row['client_batch_size']:>9}  {row['attempt']:>3}"
            if row["early_stopped"]:
                print(
                    f"{label}  {row['completed_requests']}/{row['requests']}  FAIL · 提前停止 · "
                    f"{row['metric']} ({row['statistic']}) 下界 {row['lower_bound_ms']:g} ms > {row['limit_ms']:g} ms"
                )
                continue
            prefill = f"{row['prefill_running_peak']:>7} " if cfg.pd_split else ""
            print(
                f"{label}  {row['requests']:>8}  {prefill}{row['running_peak']:>7}"
                f"  {row['waiting_peak']:>7}  {row['ttft_ms']:>9.4f}  {row['tpot_ms']:>9.4f}"
                f"  {'PASS' if row['passed'] else 'FAIL'}"
                f"{' · 快速复测' if row['quick_confirm'] else ''}"
            )
        if winner:
            print(f"\nMaximum observed running batch size = {winner[1]}")
            print(f"Corresponding client batch size     = {winner[0]}")
            if self.upper_bound_passed():
                print("搜索上限仍达标，未测试更高的客户端并发。")
        else:
            print("本次搜索没有两次均达标的并发档位。")
        print(f"报告保存在 {self.directory}")
