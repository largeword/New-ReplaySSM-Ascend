"""Read a service target and resolve a single vLLM instance without device imports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

VARIANTS = ("native", "immediate", "candidate")
ROLES = ("fused", "prefill", "decode")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/target.json"
if not DEFAULT_CONFIG.is_file():
    DEFAULT_CONFIG = Path(sys.prefix) / "share/replayssm-ascend/configs/target.json"
SCALAR_ARGS = (
    "served_model_name",
    "host",
    "port",
    "tensor_parallel_size",
    "data_parallel_size",
    "dtype",
    "mamba_cache_dtype",
    "mamba_ssm_cache_dtype",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
)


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


def _resolve_split(config: dict, transfer: dict, role: str, workers: int) -> None:
    _fields(transfer, "mooncake", {"kv_connector", "kv_connector_extra_config", "prefill", "decode"})
    extra = transfer["kv_connector_extra_config"]
    if (
        transfer["kv_connector"] != "MooncakeConnectorV2"
        or not isinstance(extra, dict)
        or extra.get("use_layerwise", False) is not False
    ):
        raise ValueError("split serving requires MooncakeConnectorV2 in pull mode (use_layerwise=false)")

    # Both roles inherit the same TP, DP, speculative window and cache geometry.
    # Mooncake reserves one handshake port per worker plus one scheduler port per DP rank.
    width = workers + config["data_parallel_size"]
    used_ports: set[int] = set()
    for name in ("prefill", "decode"):
        instance = transfer[name]
        _fields(instance, f"mooncake.{name}", {"devices", "port", "kv_port"})
        _placement(instance, workers)
        start = instance["kv_port"]
        _positive(start, f"mooncake.{name}.kv_port", 65536 - width)
        for port in (instance["port"], *range(start, start + width)):
            if port in used_ports:
                raise ValueError(f"conflicting Mooncake or HTTP port {port}")
            used_ports.add(port)
    if set(transfer["prefill"]["devices"]).intersection(transfer["decode"]["devices"]):
        raise ValueError("prefill and decode devices must be disjoint on this host")

    config["devices"] = transfer[role]["devices"]
    config["port"] = transfer[role]["port"]
    config["kv_transfer_config"] = {
        "kv_connector": transfer["kv_connector"],
        "kv_connector_extra_config": extra,
        "kv_port": transfer[role]["kv_port"],
        "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
    }


def load_config(
    path: Path = DEFAULT_CONFIG,
    *,
    role: str = "fused",
    model: str | None = None,
    mtp: int | None = None,
    eager: bool = False,
) -> dict:
    """Return the effective settings. CLI overrides never edit the JSON input."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role}")
    config = json.loads(path.read_text(encoding="utf-8"))
    _fields(
        config,
        "target",
        {
            *SCALAR_ARGS,
            "model",
            "devices",
            "enable_prefix_caching",
            "mamba_cache_mode",
            "speculative_config",
            "compilation_config",
            "enforce_eager",
        },
        ("mooncake",),
    )
    if model is not None:
        config["model"] = model
    for name in ("model", "host", "served_model_name"):
        value = config[name]
        if not isinstance(value, str) or not value.strip() or value.startswith("-"):
            raise ValueError(f"invalid {name}")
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
    for name in ("enable_prefix_caching", "enforce_eager"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    mode = "align" if config["enable_prefix_caching"] else "none"
    if config["mamba_cache_mode"] != mode:
        raise ValueError(f"mamba_cache_mode must be {mode} for the configured prefix policy")
    if config["dtype"] != "bfloat16" or config["mamba_cache_dtype"] != "bfloat16":
        raise ValueError("the service requires bfloat16 activations and convolution cache")
    if config["mamba_ssm_cache_dtype"] != "float32":
        raise ValueError("all comparison variants use float32 SSM checkpoints")
    spec = config["speculative_config"]
    _fields(spec, "speculative_config", {"method", "num_speculative_tokens"})
    if mtp is not None:
        spec["num_speculative_tokens"] = mtp
    _positive(spec["num_speculative_tokens"], "num_speculative_tokens")
    if spec["method"] != "mtp":
        raise ValueError("the service requires speculative method mtp")
    if config["max_model_len"] <= spec["num_speculative_tokens"]:
        raise ValueError("max_model_len must cover the MTP window plus the target token")
    compilation = config["compilation_config"]
    _fields(compilation, "compilation_config", {"cudagraph_mode"})
    if compilation["cudagraph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("use FULL_DECODE_ONLY or select eager execution with enforce_eager")
    if eager or config["enforce_eager"]:
        config["enforce_eager"] = True
        del config["compilation_config"]
    workers = config["tensor_parallel_size"] * config["data_parallel_size"]
    transfer = config.pop("mooncake", None)
    if role == "fused":
        _placement(config, workers)
    else:
        _resolve_split(config, transfer, role, workers)
    return config


def serve_argv(config: dict, variant: str) -> list[str]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    args = ["serve", config["model"]]
    for name in SCALAR_ARGS:
        args.extend(("--" + name.replace("_", "-"), str(config[name])))
    # vLLM 0.34 derives Mamba cache mode from prefix caching. The old mode flag is ignored.
    args.append("--enable-prefix-caching" if config["enable_prefix_caching"] else "--no-enable-prefix-caching")
    if variant != "native":
        args.append("--use-replayssm")
    if "kv_transfer_config" in config:
        # Split serving needs all hybrid state groups, including the GDN replay page.
        args.append("--no-disable-hybrid-kv-cache-manager")
    if config["enforce_eager"]:
        args.append("--enforce-eager")
    for name in ("speculative_config", "compilation_config", "kv_transfer_config"):
        if name in config:
            args.extend(
                ("--" + name.replace("_", "-"), json.dumps(config[name], separators=(",", ":"), allow_nan=False))
            )
    return args
