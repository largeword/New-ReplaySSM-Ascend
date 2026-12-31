"""直接对已启动的 vLLM 服务运行 AISBench。"""

import argparse
import json
import math
import signal
import sys
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from config import Settings

STATS = ("Average", "Min", "Max", "Median", "P75", "P90", "P99")


def service_settings(path: Path, split: bool | None) -> dict:
    """Read just the client-facing fields from a service profile."""
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("服务配置必须是 JSON 对象")
    if split is None:
        split = "proxy" in profile
    host = profile.get("host", "127.0.0.1")
    settings = {
        "pd_split": split,
        "model_name": profile["served_model_name"],
        "path": Path(profile["model"]),
    }
    if "host" in profile:
        settings["host_ip"] = "127.0.0.1" if host == "0.0.0.0" else host
    if split:
        settings["host_port"] = profile["proxy"]["port"]
        for role in ("prefill", "decode"):
            backend = profile["mooncake"][role]
            settings[role + "_port"] = backend["port"]
            if "host" in backend:
                settings[role + "_host"] = backend["host"]
        settings["max_batch_size"] = profile["mooncake"]["decode"]["max_num_seqs"]
    else:
        settings.update(host_port=profile["port"], max_batch_size=profile["max_num_seqs"])
    return settings


def ratio(value: str) -> float:
    value = value.strip()
    return float(value[:-1]) / 100 if value.endswith("%") else float(value)


def _dataset_file(value: str | Path | None) -> Path | None:
    # Interpret the reference tool's sentinel before Path turns "./none" into "none".
    if value is None or str(value).strip().casefold() in ("", "none"):
        return None
    return Path(value).expanduser().resolve()


def validate_dataset(cfg: Settings) -> None:
    if cfg.dataset_type not in ("synthetic", "normal", "prefix_cache"):
        raise ValueError("数据集类型无效")
    if cfg.prefix_num < 1 or cfg.dp < 1 or not 0 <= cfg.repeat_rate <= 1:
        raise ValueError("prefix_num 和 dp 必须为正，repeat_rate 必须在 0 到 1 之间")
    if cfg.dataset_type != "prefix_cache" and (
        cfg.prefix_test
        or cfg.repeat_rate
        or cfg.prefix_seed is not None
        or cfg.prefix_num != 1
        or cfg.dataset_prefix
        or cfg.reset_corpus
    ):
        raise ValueError("共享前缀参数需要 --dataset_type prefix_cache")
    if cfg.dataset_prefix and not cfg.dataset:
        raise ValueError("--dataset_prefix 需要 --dataset")
    if cfg.dataset and cfg.prefix_test and not cfg.dataset_prefix:
        raise ValueError("外部数据预热需要 --dataset_prefix")
    if cfg.dataset_type != "synthetic" and cfg.prefix_len:
        raise ValueError("--prefix-len 用于合成数据，GSM8K 共享前缀请使用 --repeat_rate")
    if (cfg.length_mean is None) != (cfg.length_std is None) or (
        (cfg.length_min is None) != (cfg.length_max is None)
    ):
        raise ValueError("length_mean 和 length_std、length_min 和 length_max 须分别成对指定")
    if cfg.length_mean is not None and (
        cfg.length_mean <= 0 or not math.isfinite(cfg.length_std) or cfg.length_std < 0
    ):
        raise ValueError("长度均值必须为正，标准差必须非负")
    if cfg.length_min is not None and not 1 <= cfg.length_min <= cfg.length_max:
        raise ValueError("请检查 length_min 和 length_max")
    variable = cfg.length_mean is not None or cfg.length_min is not None
    if (variable or cfg.length_mix) and (cfg.dataset_type == "synthetic" or cfg.dataset):
        raise ValueError("变长参数仅用于工具生成的 GSM8K 数据")
    if cfg.length_mix and (variable or cfg.repeat_rate >= 1):
        raise ValueError("length_mix 与其他变长参数或 100% 重复率互斥")
    if cfg.prefix_mode not in ("per_tier", "shared") or (cfg.prefix_mode == "shared" and not cfg.length_mix):
        raise ValueError("shared 模式需要 --length_mix")
    if (
        cfg.dataset_type == "prefix_cache"
        and not cfg.dataset
        and not variable
        and not cfg.length_mix
        and cfg.repeat_rate < 1
        and cfg.input_len - int(cfg.input_len * cfg.repeat_rate) < 3
    ):
        raise ValueError("请在共享前缀后保留至少 3 个 token，或使用 100% 共享前缀")
    if cfg.prefix_seed is not None and (
        cfg.dataset
        or cfg.prefix_num != 1
        or cfg.repeat_rate != 1
        or cfg.length_mix
        or variable
        or cfg.reset_corpus
    ):
        raise ValueError("prefix_seed 只适用于生成单个定长、100% 共享前缀，不能同时重置语料")
    if cfg.dataset_type == "synthetic" and cfg.reverse_dataset:
        raise ValueError("--reverse_dataset 仅适用于 GSM8K 数据")


def validate(cfg: Settings) -> Settings:
    if (cfg.ttft_ms is None) != (cfg.tpot_ms is None):
        raise ValueError("请同时设置 TTFT 和 TPOT 两个时延上限")
    if cfg.quick_confirm and not cfg.searching:
        raise ValueError("--quick-confirm 仅用于自动搜索，请同时设置 --ttft-ms 和 --tpot-ms")
    if not cfg.searching and cfg.concurrency is None:
        raise ValueError("请指定固定并发 --concurrency 或同时提供 --ttft-ms 和 --tpot-ms")
    if cfg.searching:
        if cfg.repeat != 1:
            raise ValueError("--repeat 用于固定并发，搜索会自动复测")
        for value in (cfg.ttft_ms, cfg.tpot_ms):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("两个时延上限均须为正数，单位为毫秒")
    if cfg.ttft_stat not in STATS or cfg.tpot_stat not in STATS:
        raise ValueError(f"统计列必须为 {', '.join(STATS)}")
    if cfg.warmup_mode not in ("isolated", "native") or cfg.search not in ("binary", "full"):
        raise ValueError("预热模式或搜索模式无效")
    upper = cfg.concurrency if cfg.concurrency is not None else cfg.max_batch_size
    if upper is None:
        upper = 32 if cfg.pd_split else 64
    if (
        type(upper) is not int
        or type(cfg.min_batch_size) is not int
        or not 1 <= cfg.min_batch_size <= upper <= 100000
    ):
        raise ValueError("并发范围必须满足 1 <= min_batch_size <= max_batch_size <= 100000")
    if cfg.num_prompts is not None and not upper <= cfg.num_prompts <= 2**20:
        raise ValueError("data_num 必须覆盖最大客户端并发且不超过 1048576")
    if not 0 < cfg.input_len <= 2**20 or not 0 <= cfg.prefix_len <= cfg.input_len:
        raise ValueError("输入长度必须为正，公共前缀长度应在零和输入长度之间")
    if cfg.output_len < 1 or (cfg.searching and cfg.output_len < 2):
        raise ValueError("输出长度应为正，自动搜索至少需要两个输出 token")
    if not 0 <= cfg.request_rate <= 64000 or cfg.repeat < 1 or cfg.npu_num < 1:
        raise ValueError("request_rate 应在 0 到 64000 之间，repeat 和 npu_num 必须为正")
    if (
        not 0 <= cfg.num_warmups <= 2**20
        or cfg.interval_ms <= 0
        or not math.isfinite(cfg.cooldown)
        or cfg.cooldown < 0
    ):
        raise ValueError("请检查预热次数、采样间隔与轮次间隔")
    for host in (cfg.host_ip, cfg.prefill_host or cfg.host_ip, cfg.decode_host or cfg.host_ip):
        if not isinstance(host, str) or not host.strip() or any(c in host for c in "/ :"):
            raise ValueError(f"请指定有效的 IPv4 地址或主机名，当前为 {host!r}")
    for port in (cfg.host_port, cfg.prefill_port, cfg.decode_port):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"无效端口 {port!r}")
    if not isinstance(cfg.model_name, str) or not cfg.model_name.strip():
        raise ValueError("请指定模型名称")
    url = cfg.url.strip().rstrip("/")
    if url:
        if "://" not in url:
            url = "http://" + url
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or parsed.port == 0
        ):
            raise ValueError("URL 应为 HTTP(S) 服务根地址，不含认证信息和查询参数")
    cfg = replace(cfg, dataset=_dataset_file(cfg.dataset), dataset_prefix=_dataset_file(cfg.dataset_prefix))
    if cfg.dataset and cfg.dataset_type == "synthetic":
        cfg = replace(cfg, dataset_type="normal")
    validate_dataset(cfg)
    return replace(
        cfg,
        url=url,
        max_batch_size=upper,
        **{
            key: Path(value).expanduser().resolve()
            for key in ("path", "work_dir", "dataset_path")
            if (value := getattr(cfg, key)) is not None
        },
    )


def parse_args(argv=None) -> Settings:
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS, allow_abbrev=False
    )

    def option(name, *extra, **kwargs):
        aliases = list(dict.fromkeys([name.replace("_", "-"), name, *extra]))
        parser.add_argument(*("--" + a for a in aliases), dest=name, **kwargs)

    option("config", type=Path, help="可选的 vLLM 服务目标 JSON")
    option("pd_split", action=argparse.BooleanOptionalAction, help="通过 PD 代理压测并采集两个后端")
    option("concurrency", type=int, help="固定并发。提供两个时延上限时先测此并发，并将其作为搜索上限")
    for metric in ("ttft", "tpot"):
        option(metric + "_ms", type=float, help=metric.upper() + " 毫秒上限")
        option(metric + "_stat", choices=STATS, type=str.title, help="AISBench 全程报告统计列")
    for name in ("host_ip", "prefill_host", "decode_host", "model_name", "url", "length_mix"):
        option(name)
    for name in (
        "host_port",
        "prefill_port",
        "decode_port",
        "input_len",
        "output_len",
        "prefix_len",
        "min_batch_size",
        "max_batch_size",
        "interval_ms",
        "repeat",
        "npu_num",
        "prefix_num",
        "dp",
        "warmup_output_len",
        "seed",
        "prefix_seed",
        "length_mean",
        "length_min",
        "length_max",
    ):
        option(name, type=int)
    option("num_prompts", "data_num", "data-num", type=int, help="每档正式请求数")
    option("path", "model_path", "model-path", type=Path, help="本地模型或分词器目录")
    option("work_dir", "output_dir", "output-dir", type=Path, help="结果根目录")
    option("dataset_path", type=Path, help="GSM8K 语料使用记录目录")
    option("dataset_type", choices=("synthetic", "normal", "prefix_cache"), help="默认使用 AISBench 合成数据")
    option("dataset", help="外部 GSM8K JSONL，none 等同于省略")
    option("dataset_prefix", help="外部预热 JSONL，none 等同于省略")
    option("repeat_rate", type=ratio, help="共享比例，如 0.5 或 50%%")
    option("prefix_mode", choices=("per_tier", "shared"))
    option("num_warmups", type=int, help="每轮普通预热请求数，默认 0。--prefix_test 单独控制前缀预热")
    option("warmup_mode", choices=("isolated", "native"))
    option("search", choices=("binary", "full"))
    option(
        "early_stop",
        action=argparse.BooleanOptionalAction,
        help="自动搜索时，复测中确定时延必定超限就提前结束该轮，默认开启",
    )
    option(
        "quick_confirm",
        action=argparse.BooleanOptionalAction,
        help="自动搜索时，无公共前缀的合成数据首轮两项平均时延均不超过各自上限的 90%% 才缩短复测",
    )
    option("test_type", choices=("stream",), help="流式性能测试")
    for name in ("prefix_test", "enable_think", "reset_corpus", "reverse_dataset"):
        option(name, action="store_true")
    for name in ("request_rate", "length_std", "cooldown"):
        option(name, type=float)
    args = vars(parser.parse_args(argv))
    args.pop("test_type", None)
    path = args.pop("config", None)
    try:
        profile = service_settings(path, args.get("pd_split")) if path else {}
        defaults = Settings()
        if (
            "concurrency" in args
            and "max_batch_size" in args
            and args["concurrency"] != args["max_batch_size"]
        ):
            raise ValueError("--concurrency 和 --max-batch-size 指定了不同的上限")
        search_requested = args.get("ttft_ms", defaults.ttft_ms) is not None
        if ("max_batch_size" in args or (profile and search_requested)) and "concurrency" not in args:
            defaults = replace(defaults, concurrency=None)
        if profile or "host_ip" in args or "host_port" in args:
            defaults = replace(defaults, url="")
        return validate(replace(defaults, **(profile | args)))
    except (TypeError, ValueError, OSError, KeyError) as exc:
        parser.error(f"配置无效 {exc}")


def main(argv=None) -> int:
    settings = parse_args(argv)
    try:
        from benchmark.runner import run

        return run(settings)
    except KeyboardInterrupt:
        print("已中止压测，保留已有结果。", file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"压测失败，{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
