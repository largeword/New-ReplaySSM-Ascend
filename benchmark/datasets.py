"""Prepare a single GSM8K snapshot for all trials, without editing AISBench or its reference."""

from __future__ import annotations

import fcntl
import json
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import Settings

SOURCE = Path(__file__).resolve().parents[1] / "reference" / "aisbench_auto_tools_prefix"


@dataclass(frozen=True)
class Dataset:
    full: Path
    warmup: Path | None
    count: int
    warmup_count: int
    repeat_rate: float


def _worker():
    # Only the generator subprocess imports the reference's unqualified modules.
    # Replace the script directory so datasets.py cannot shadow Hugging Face datasets.
    sys.path[0] = str(SOURCE)
    import generate_dataset as generator

    options = json.load(sys.stdin)
    random.seed(options["seed"])
    warmup, full = generator.create_multi_prefix_dataset(save_path=".", **options)
    rate = options["repeat_rate"]
    if options["length_mix"] and options["prefix_flag"]:
        rate = generator.mix_plan_summary(options["length_mix"], options["number"], rate, options["seed"])[
            "h_eff"
        ]
    Path("generated.json").write_text(json.dumps([full, warmup, rate]), encoding="utf-8")


def _generate(cfg: Settings, work: Path, count: int) -> tuple[Path, Path | None, float]:
    if not (SOURCE / "GSM8K.jsonl").is_file():
        raise RuntimeError("请先执行 git submodule update --init reference/aisbench_auto_tools_prefix")
    prefix = cfg.dataset_type == "prefix_cache"
    options = {
        "tokenizer_path": str(cfg.path.resolve()),
        "input_len": cfg.input_len,
        "number": count,
        "prefix_flag": int(prefix),
        "dp": cfg.dp,
        "repeat_rate": cfg.repeat_rate if prefix else 0,
        "seed": cfg.seed,
        "prefix_num": cfg.prefix_num,
        "prefix_seed": cfg.prefix_seed,
        "length_mean": cfg.length_mean,
        "length_std": cfg.length_std,
        "length_min": cfg.length_min,
        "length_max": cfg.length_max,
        "length_mix": cfg.length_mix,
        "prefix_mode": cfg.prefix_mode,
    }
    (work / "GSM8K.jsonl").symlink_to(SOURCE / "GSM8K.jsonl")
    log = work / "generate.log"

    def run():
        with log.open("wb") as out:
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve())],
                cwd=work,
                input=json.dumps(options).encode(),
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            message = "".join(ch for ch in lines[-1] if ch.isprintable()) if lines else ""
            raise RuntimeError(f"GSM8K 数据生成失败，{message[-500:]}，详见 {log}")

    if prefix and cfg.prefix_seed is None:
        # The reference uses relative paths. Keep only successful draws in the shared history.
        state = cfg.dataset_path.resolve()
        if state.is_relative_to(SOURCE.parent):
            raise ValueError("请将语料记录保存在 reference 目录之外")
        state.mkdir(parents=True, exist_ok=True)
        history = state / "picked_ids.txt"
        local = work / history.name
        with (state / "corpus.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if history.exists() and not cfg.reset_corpus:
                shutil.copyfile(history, local)
            else:
                local.touch()
            run()
            tmp = state / "picked_ids.tmp"
            shutil.copyfile(local, tmp)
            tmp.replace(history)
    else:
        run()
    full, warmup, rate = json.loads((work / "generated.json").read_text(encoding="utf-8"))
    return work / full, work / warmup if warmup else None, rate


def _questions(source: Path):
    with source.open(encoding="utf-8-sig") as src:
        for index, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{source} 第 {index} 行 JSON 无效") from exc
            question = data.get("question") if isinstance(data, dict) else None
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{source} 第 {index} 行缺少有效的 question")
            data.setdefault("answer", "none")
            yield data


def _snapshot(source: Path, target: Path, limit: int | None = None, block: int = 1) -> tuple[Path, int]:
    """Freeze external inputs, reversing alternating blocks when requested."""
    if source.parent == target.parent and block == 1:
        # Generated files are already private to this run. Avoid duplicating large prompts.
        target = source
        count = sum(1 for _ in _questions(source))
    else:
        count = 0
        selected = islice(_questions(source), limit)
        with target.open("x", encoding="utf-8") as dst:
            while chunk := list(islice(selected, block)):
                if count // block % 2 == 0:
                    chunk.reverse()
                for row in chunk:
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += len(chunk)
    if not count or (limit is not None and count != limit):
        raise ValueError(f"{source} 有 {count} 条有效数据，需要 {limit or 1} 条")
    return target, count


def _external_rate(cfg: Settings, count: int) -> float:
    path = cfg.dataset
    manifest = path.with_name("manifest.json")
    if path.name != "full.jsonl" or path.parent.name != "mix" or not manifest.is_file():
        return cfg.repeat_rate
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{manifest} 格式无效")
    expected = dict(dp=cfg.dp, prefix_num=cfg.prefix_num, data_num=count, seed=cfg.seed)
    for key, value in expected.items():
        if key in meta and str(meta[key]) != str(value):
            raise ValueError(f"{manifest} 中的 {key} 与压测参数不一致")
    rate = meta.get("h_eff", cfg.repeat_rate)
    if not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
        raise ValueError(f"{manifest} 中的 h_eff 无效")
    return 0 if meta.get("warmup_mode") == "ordinary" else rate


def prepare(cfg: Settings, directory: Path) -> Dataset:
    data = directory.resolve() / "data"
    if data.is_relative_to(SOURCE.parent):
        raise ValueError("请将数据保存在 reference 目录之外")
    data.mkdir(parents=True)
    limit = cfg.num_prompts
    if cfg.dataset is None:
        limit = limit or 4 * cfg.max_batch_size
        source, prefix, rate = _generate(cfg, data, limit)
    else:
        source, prefix, rate = cfg.dataset, cfg.dataset_prefix, cfg.repeat_rate

    block = cfg.prefix_num * (cfg.dp if rate == 1 else 1) if cfg.reverse_dataset else 1
    full, count = _snapshot(source, data / "full.jsonl", limit, block)
    if count < cfg.max_batch_size:
        raise ValueError(f"数据集仅有 {count} 条，无法覆盖并发上限 {cfg.max_batch_size}")
    if cfg.dataset is not None:
        rate = _external_rate(cfg, count)

    warmup, warmup_count = None, 0
    if cfg.prefix_test:
        if not prefix:
            raise ValueError("外部数据集使用 --prefix_test 时需要 --dataset_prefix")
        warmup, warmup_count = _snapshot(prefix, data / "warmup.jsonl")
        if rate and warmup_count % (cfg.dp * cfg.prefix_num):
            print("警告，前缀行数未覆盖完整的 dp × prefix_num 分组，部分引擎可能未预热。")
    return Dataset(full, warmup, count, warmup_count, rate)


if __name__ == "__main__":
    _worker()
