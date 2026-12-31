"""Read a service target and resolve a single vLLM instance without device imports."""

from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path

VARIANTS = ("native", "candidate")
ROLES = ("fused", "prefill", "decode")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/target.json"
if not DEFAULT_CONFIG.is_file():
    DEFAULT_CONFIG = Path(sys.prefix) / "share/replayssm-ascend/configs/target.json"
DEFAULT_SPLIT_CONFIG = DEFAULT_CONFIG.with_name("target_pd_split.json")
SCALAR_ARGS = (
    "served_model_name",
    "port",
    "tensor_parallel_size",
    "data_parallel_size",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
)
CANDIDATE_DEFAULTS = {
    "host": "127.0.0.1",
    "dtype": "bfloat16",
    "mamba_cache_dtype": "bfloat16",
    "mamba_ssm_cache_dtype": "float32",
}
OPTIONAL_TEXT_ARGS = (
    *CANDIDATE_DEFAULTS,
    "allowed_local_media_path",
    "mm_encoder_tp_mode",
    "distributed_executor_backend",
    "reasoning_parser",
    "all2all_backend",
)
OPTIONAL_SCALAR_ARGS = ("api_server_count", "seed", "mm_processor_cache_gb", *OPTIONAL_TEXT_ARGS)
OPTIONAL_FLAGS = ("async_scheduling", "trust_remote_code", "disable_hybrid_kv_cache_manager")


def _fields(value: dict, name: str, required: set[str], optional: tuple[str, ...] = ()) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    if missing := required.difference(value):
        raise ValueError(f"{name} is missing {sorted(missing)}")
    if unknown := value.keys() - required - set(optional):
        raise ValueError(f"{name} has unknown settings {sorted(unknown)}")


def _positive(number: int, name: str, limit: int | None = None) -> None:
    if type(number) is not int or number < 1 or (limit is not None and number > limit):
        raise ValueError(f"invalid {name} value {number!r}")


def defer_flush_enabled(replay: dict) -> bool:
    _fields(replay, "additional_config.replayssm_config", set(), ("defer_flush",))
    enabled = replay.get("defer_flush", False)
    if type(enabled) is not bool:
        raise ValueError("additional_config.replayssm_config.defer_flush must be boolean")
    return enabled


def _placement(instance: dict, workers: int) -> None:
    _positive(instance["port"], "port", 65535)
    devices = instance["devices"]
    if (
        not isinstance(devices, list)
        or len(devices) != workers
        or any(type(i) is not int or i < 0 for i in devices)
        or len(set(devices)) != workers
    ):
        raise ValueError(f"devices must list exactly {workers} distinct nonnegative integer IDs (TP × DP)")


_ROLE_OVERRIDES = (
    "max_num_seqs",
    "allowed_local_media_path",
    "mm_processor_cache_gb",
    "mm_encoder_tp_mode",
    "distributed_executor_backend",
    "disable_hybrid_kv_cache_manager",
)


def _validate_topology(config: dict, transfer: dict, proxy: dict | None) -> None:
    # Mooncake reserves one handshake port per worker plus one scheduler port per DP rank.
    tp, dp = config.get("tensor_parallel_size"), config.get("data_parallel_size")
    _positive(tp, "tensor_parallel_size")
    _positive(dp, "data_parallel_size")
    workers = tp * dp
    width = workers + dp
    used_ports: set[int] = set()
    if proxy is not None:
        _fields(proxy, "proxy", {"port", "script"})
        _positive(proxy["port"], "proxy.port", 65535)
        used_ports.add(proxy["port"])
        if not isinstance(proxy["script"], str) or not proxy["script"].strip() or proxy["script"].startswith("-"):
            raise ValueError("invalid proxy.script")
    engine_ids = set()
    for name in ("prefill", "decode"):
        instance = transfer[name]
        _fields(instance, f"mooncake.{name}", {"devices", "port", "kv_port"}, ("engine_id", "env", *_ROLE_OVERRIDES))
        _placement(instance, workers)
        if "engine_id" in instance:
            engine = instance["engine_id"]
            if not isinstance(engine, str) or not engine.strip() or engine in engine_ids:
                raise ValueError("Mooncake engine_id values must be distinct nonempty strings")
            engine_ids.add(engine)
        if instance.get("disable_hybrid_kv_cache_manager", config.get("disable_hybrid_kv_cache_manager", False)):
            raise ValueError("split serving requires disable_hybrid_kv_cache_manager=false")
        start = instance["kv_port"]
        _positive(start, f"mooncake.{name}.kv_port", 65536 - width)
        for port in (instance["port"], *range(start, start + width)):
            if port in used_ports:
                raise ValueError(f"conflicting Mooncake or HTTP port {port}")
            used_ports.add(port)
    if set(transfer["prefill"]["devices"]).intersection(transfer["decode"]["devices"]):
        raise ValueError("prefill and decode devices must be disjoint on this host")


def _split_env(config: dict, instance: dict) -> dict:
    env = {}
    for source in (config.get("env", {}), instance.get("env", {})):
        if not isinstance(source, dict) or any(
            not key.isidentifier() or not isinstance(v, str) for key, v in source.items()
        ):
            raise ValueError("env must map environment variable names to strings")
        env.update(source)
    if card := env.get("NETWORK_CARD_NAME"):
        for key in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
            env[key] = card
    if "host" in config:
        env["IP_ADDRESS"] = env["HCCL_IF_IP"] = config["host"]
    if "custom_op_lib" in config and not isinstance(config["custom_op_lib"], str):
        raise ValueError("invalid custom_op_lib")
    return env


def _resolve_split(config: dict, role: str) -> dict:
    transfer = config.pop("mooncake", None)
    if transfer is None:
        raise ValueError("PD split requires a mooncake section. Use configs/target_pd_split.json")
    _fields(
        transfer, "mooncake", {"kv_connector", "prefill", "decode"}, ("kv_connector_extra_config", "kv_buffer_device")
    )
    extra = transfer.get("kv_connector_extra_config", {})
    if (
        transfer["kv_connector"] != "MooncakeConnectorV2"
        or not isinstance(extra, dict)
        or extra.get("use_layerwise", False) is not False
    ):
        raise ValueError("split serving requires MooncakeConnectorV2 in pull mode (use_layerwise=false)")
    _validate_topology(config, transfer, config.pop("proxy", None))
    # Both roles inherit the same TP, DP, speculative window and cache geometry.
    instance = transfer[role]
    config.update({key: instance[key] for key in ("devices", "port", *_ROLE_OVERRIDES) if key in instance})
    config["env"] = _split_env(config, instance)
    for name in ("prefill", "decode"):
        sizes = {"dp_size": config["data_parallel_size"], "tp_size": config["tensor_parallel_size"]}
        if extra.setdefault(name, sizes) != sizes:
            raise ValueError(f"Mooncake {name} parallel sizes must match the model")
    kv = {
        "kv_connector": transfer["kv_connector"],
        "kv_connector_extra_config": extra,
        "kv_port": instance["kv_port"],
        "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
    }
    if "engine_id" in instance:
        kv["engine_id"] = instance["engine_id"]
    if "kv_buffer_device" in transfer:
        if transfer["kv_buffer_device"] != "npu":
            raise ValueError("Mooncake kv_buffer_device must be npu")
        kv["kv_buffer_device"] = "npu"
    return kv


def load_config(
    path: Path | dict | None = None,
    *,
    role: str = "fused",
    model: str | None = None,
    mtp: int | None = None,
    eager: bool = False,
) -> dict:
    """Return the effective settings. CLI overrides never edit the JSON input."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role}")
    if path is None:
        path = DEFAULT_CONFIG if role == "fused" else DEFAULT_SPLIT_CONFIG
    # Both children of a supervised deployment use the same snapshot of the file.
    config = deepcopy(path) if isinstance(path, dict) else json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("target must be a JSON object")
    if role == "fused":
        if "mooncake" in config and "devices" not in config:
            raise ValueError("this is a PD split config. Use --pd-split or --role prefill/decode")
        config.pop("mooncake", None)
        config.pop("proxy", None)
    else:
        kv = _resolve_split(config, role)
    # Also accept the spelling of these two options on the vLLM command line.
    for key in ("use-replayssm", "additional-config"):
        if key in config:
            canonical = key.replace("-", "_")
            if canonical in config:
                raise ValueError(f"specify only one of {key} and {canonical}")
            config[canonical] = config.pop(key)
    _fields(
        config,
        "target",
        {
            *SCALAR_ARGS,
            "model",
            "devices",
            "enable_prefix_caching",
            "speculative_config",
            "compilation_config",
            "enforce_eager",
        },
        (
            "use_replayssm",
            "mamba_cache_mode",
            "additional_config",
            *OPTIONAL_SCALAR_ARGS,
            *OPTIONAL_FLAGS,
            *(("env", "custom_op_lib") if role != "fused" else ()),
        ),
    )
    if type(config.setdefault("use_replayssm", False)) is not bool:
        raise ValueError("use_replayssm must be boolean")
    extra = config.get("additional_config", {})
    if not isinstance(extra, dict):
        raise TypeError("additional_config must be a JSON object")
    if config["use_replayssm"]:
        defer_flush_enabled(extra.get("replayssm_config", {}))
    else:
        extra.pop("replayssm_config", None)
        if not extra:
            config.pop("additional_config", None)
    if model is not None:
        config["model"] = model
    for name in ("model", "served_model_name", *OPTIONAL_TEXT_ARGS):
        if name not in config:
            continue
        value = config[name]
        if not isinstance(value, str) or not value.strip() or value.startswith("-"):
            raise ValueError(f"invalid {name}")
    if "api_server_count" in config:
        _positive(config["api_server_count"], "api_server_count")
    if "seed" in config and type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if "mm_processor_cache_gb" in config:
        cache = config["mm_processor_cache_gb"]
        if type(cache) not in (float, int) or not math.isfinite(cache) or cache < 0:
            raise ValueError("mm_processor_cache_gb must be a nonnegative number")
    for name in (
        "tensor_parallel_size",
        "data_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
    ):
        _positive(config[name], name)
    if config["max_num_batched_tokens"] < config["max_num_seqs"]:
        raise ValueError("max_num_batched_tokens must cover max_num_seqs")
    memory = config["gpu_memory_utilization"]
    if type(memory) not in (int, float) or not 0 < memory <= 1:
        raise ValueError("gpu_memory_utilization must lie in (0, 1]")
    for name in ("enable_prefix_caching", "enforce_eager", *OPTIONAL_FLAGS):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    mode = "align" if config["enable_prefix_caching"] else "none"
    # Older JSON profiles may include this redundant local hint. Never forward it.
    if config.pop("mamba_cache_mode", mode) != mode:
        raise ValueError(f"mamba_cache_mode must be {mode} for the configured prefix policy")
    spec = config["speculative_config"]
    _fields(spec, "speculative_config", {"method", "num_speculative_tokens"})
    if mtp is not None:
        spec["num_speculative_tokens"] = mtp
    _positive(spec["num_speculative_tokens"], "num_speculative_tokens")
    if spec["method"] not in ("mtp", "qwen3_5_mtp"):
        raise ValueError("the service requires speculative method mtp or qwen3_5_mtp")
    if config["max_model_len"] <= spec["num_speculative_tokens"]:
        raise ValueError("max_model_len must cover the MTP window plus the target token")
    compilation = config["compilation_config"]
    _fields(compilation, "compilation_config", {"cudagraph_mode"}, ("cudagraph_capture_sizes",))
    if "cudagraph_capture_sizes" in compilation:
        sizes = compilation["cudagraph_capture_sizes"]
        if not isinstance(sizes, list) or not sizes:
            raise ValueError("cudagraph_capture_sizes must be a nonempty list")
        for size in sizes:
            _positive(size, "cudagraph_capture_sizes")
    if compilation["cudagraph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("use FULL_DECODE_ONLY or select eager execution with enforce_eager")
    if eager or config["enforce_eager"]:
        config["enforce_eager"] = True
        del config["compilation_config"]
    if role == "fused":
        _placement(config, config["tensor_parallel_size"] * config["data_parallel_size"])
    else:
        config["kv_transfer_config"] = kv
    return config


def resolve_launch(config: dict, variant: str | None) -> tuple[str, dict, list[str]]:
    """Resolve explicit comparison modes without mutating a shared target."""
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    config = config.copy()
    extra = config.get("additional_config", {}).copy()
    replay = extra.pop("replayssm_config", {})
    # The native vLLM flag is independent of whether our plugin is active.
    use_replayssm = config.setdefault("use_replayssm", False)
    deferred = variant != "native" and use_replayssm is True and defer_flush_enabled(replay)
    variant = "candidate" if deferred else "native"
    if variant == "candidate":
        config = {**CANDIDATE_DEFAULTS, **config}
        if config["dtype"] != "bfloat16" or config["mamba_cache_dtype"] != "bfloat16":
            raise ValueError("ReplaySSM requires bfloat16 activations and convolution cache")
        if config["mamba_ssm_cache_dtype"] != "float32":
            raise ValueError("ReplaySSM requires float32 SSM checkpoints")
        # Keep the user's switch visible in the plan and cache key. Ascend
        # revalidates additional_config when MTP builds the draft VllmConfig.
        config["additional_config"] = {**extra, "replayssm_config": replay}
    elif extra:
        config["additional_config"] = extra
    else:
        config.pop("additional_config", None)
    args = ["serve", config["model"]]
    for name in (*SCALAR_ARGS, *OPTIONAL_SCALAR_ARGS):
        if name in config:
            args.extend(("--" + name.replace("_", "-"), str(config[name])))
    for name in ("enable_prefix_caching", *OPTIONAL_FLAGS):
        if name in config:
            args.append(("--" if config[name] else "--no-") + name.replace("_", "-"))
    if use_replayssm:
        args.append("--use-replayssm")
    if config["enforce_eager"]:
        args.append("--enforce-eager")
    for name in ("speculative_config", "compilation_config", "kv_transfer_config"):
        if name in config:
            args.extend(
                ("--" + name.replace("_", "-"), json.dumps(config[name], separators=(",", ":"), allow_nan=False))
            )
    if extra:
        args.extend(("--additional-config", json.dumps(extra, separators=(",", ":"), allow_nan=False)))
    return variant, config, args


def serve_argv(config: dict, variant: str | None = None) -> list[str]:
    return resolve_launch(config, variant)[2]
