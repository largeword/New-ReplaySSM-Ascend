"""Launch fused vLLM, a single PD role, or a supervised pair and proxy."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from importlib import metadata
from pathlib import Path

from . import _LAUNCH_ENV
from ._revision import upstream_revisions
from .config import DEFAULT_SPLIT_CONFIG, ROLES, VARIANTS, defer_flush_enabled, load_config, resolve_launch
from .supervisor import run_services, run_split

_ASCEND_PLUGINS = ("ascend", "ascend_model", "ascend_model_loader", "ascend_kv_connector", "ascend_service_profiling")
_PROXIES = [
    name for scheme in ("ftp", "http", "https", "all") for name in (scheme + "_proxy", scheme.upper() + "_PROXY")
]
_LOG_ROOT = Path("artifacts/logs")


def _cache_key(config: dict, variant: str, role: str) -> str:
    # The outer vLLM graph cache may otherwise reuse a graph captured with a different plugin.
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode())
    digest.update(upstream_revisions().encode())
    for dist in ("torch", "torch-npu", "triton-ascend"):
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            version = "absent"
        digest.update(f"{dist}={version}\n".encode())
    package = Path(__file__).resolve().parent
    for source in sorted(package.rglob("*.py")):
        digest.update(str(source.relative_to(package)).encode())
        digest.update(source.read_bytes())
    return f"{variant}-{role}-{digest.hexdigest()[:20]}"


def service_plan(config: dict, variant: str | None, role: str, base: dict[str, str]) -> dict:
    """Expose only launch variables, never the full inherited environment."""
    variant, config, argv = resolve_launch(config, variant)
    env = {**config.get("env", {}), "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, config["devices"]))}
    plan = {"variant": variant, "role": role, "config": config, "vllm_argv": argv, "env": env}
    if role != "fused":
        plan["unset_env"] = _PROXIES
        if library := config.get("custom_op_lib"):
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (library, base.get("LD_LIBRARY_PATH"))))
    if variant != "candidate":
        return plan

    key = _cache_key(config, variant, role)
    cache_base = Path(base.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    vllm_cache = Path(base.get("VLLM_CACHE_ROOT") or cache_base / "vllm").expanduser()
    triton_cache = Path(base.get("TRITON_CACHE_DIR") or cache_base / "triton").expanduser()
    plugins = [item.strip() for item in base.get("VLLM_PLUGINS", "").split(",")]
    plugins = [name for name in plugins if name and name != "replayssm_ascend"]
    # Our entry module registers directly. Never load a second copy from an
    # older installation through vLLM's general plugin discovery.
    plugins.extend(_ASCEND_PLUGINS)
    env.update(
        VLLM_CACHE_ROOT=str(vllm_cache / "replayssm" / key),
        TRITON_CACHE_DIR=str(triton_cache / "replayssm" / key),
        REPLAYSSM_VARIANT=variant,
        REPLAYSSM_ROLE=role,
        VLLM_PLUGINS=",".join(dict.fromkeys(plugins)),
    )
    return plan


def _preflight(variant: str) -> None:
    if variant != "candidate":
        return
    missing = [name for name in ("torch_npu", "vllm_ascend") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Ascend runtime missing {', '.join(missing)}. Use the NPU environment or pass --plan.")


def _command(plan: dict) -> tuple[list[str], dict[str, str]]:
    # exec starts the loader with the per-role library search path already set.
    env = dict(os.environ)
    env.pop("REPLAYSSM_VARIANT", None)
    env.pop("REPLAYSSM_ROLE", None)
    env.update(plan["env"])
    for key in (_LAUNCH_ENV, *plan.get("unset_env", ())):
        env.pop(key, None)
    if plan["role"] == "proxy":
        return plan["argv"], env
    module = "replayssm_ascend._candidate" if plan["variant"] == "candidate" else "vllm.entrypoints.cli.main"
    return [sys.executable, "-u", "-m", module, *plan["vllm_argv"]], env


def run_service(plan: dict, log_dir: Path | None = None) -> int:
    role = plan["role"]
    log_root = log_dir / ("pd_fusion" if role == "fused" else "pd_split") if log_dir else None
    banner = "[replayssm] " + json.dumps(plan, sort_keys=True) if plan["variant"] == "candidate" else None
    return run_services({role: _command(plan)}, log_root, banner=banner)


def run_candidate(argv: list[str]) -> int:
    _preflight("candidate")
    os.environ[_LAUNCH_ENV] = "1"
    try:
        return _run_vllm(argv)
    finally:
        os.environ.pop(_LAUNCH_ENV, None)


def _run_vllm(argv: list[str]) -> int:
    # Ascend can load its platform validator before vLLM invokes general plugins.
    from .plugin import register

    register()
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        raise RuntimeError(f"expected Ascend, vLLM selected {current_platform.device_type!r}")
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = ["vllm", *argv]
    return vllm_main() or 0


def _plan_role(args, target: Path | dict | None, role: str) -> dict:
    config = load_config(target, role=role, model=args.model, mtp=args.mtp, eager=args.eager)
    if args.additional_config is not None and config["use_replayssm"] and args.variant != "native":
        extra = json.loads(args.additional_config)
        if not isinstance(extra, dict) or set(extra) != {"replayssm_config"}:
            raise ValueError("--additional-config requires a replayssm_config object")
        defer_flush_enabled(extra["replayssm_config"])
        config.setdefault("additional_config", {}).update(extra)
    return service_plan(config, args.variant, role, dict(os.environ))


def _plan_split(args) -> dict:
    target = json.loads((args.config or DEFAULT_SPLIT_CONFIG).read_text(encoding="utf-8"))
    if not isinstance(target, dict) or not target.get("proxy"):
        raise ValueError("--pd-split requires a proxy section. Use configs/target_pd_split.json")
    plans = {role: _plan_role(args, target, role) for role in ("prefill", "decode")}
    proxy = target["proxy"]
    if not args.plan and not Path(proxy["script"]).is_file():
        raise ValueError(f"proxy script not found: {proxy['script']}. Set proxy.script in the split config")
    host = target.get("host", "127.0.0.1")
    argv = [sys.executable, "-u", proxy["script"], "--host", host, "--port", str(proxy["port"])]
    for role, prefix in (("prefill", "prefiller"), ("decode", "decoder")):
        config = plans[role]["config"]
        argv.extend((f"--{prefix}-hosts", config.get("host", host), f"--{prefix}-ports", str(config["port"])))
    plans["proxy"] = {"role": "proxy", "argv": argv, "env": {}, "unset_env": _PROXIES}
    return plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="defaults to target.json or target_pd_split.json for split serving")
    parser.add_argument("--log-dir", type=Path, help="base directory for pd_fusion and pd_split logs")
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        help="native runs upstream vLLM with the configured use_replayssm flag, candidate enables deferred flush when configured",
    )
    parser.add_argument("--additional-config", help="override replayssm_config.defer_flush with a JSON object")
    deployment = parser.add_mutually_exclusive_group()
    deployment.add_argument("--role", choices=ROLES, default="fused", help="run a single vLLM instance")
    deployment.add_argument("--pd-split", action="store_true", help="start prefill, decode and the Mooncake proxy")
    parser.add_argument("--model", help="override the checkpoint path or model ID")
    parser.add_argument("--mtp", choices=(3, 7), type=int)
    parser.add_argument("--eager", action="store_true", help="disable graph capture for this launch")
    parser.add_argument("--plan", action="store_true", help="print the resolved JSON launch plan and exit")
    args = parser.parse_args(argv)
    try:
        plan = _plan_split(args) if args.pd_split else _plan_role(args, args.config, args.role)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    if args.pd_split:
        commands = {role: _command(child) for role, child in plan.items()}
        return run_split(commands, (args.log_dir or _LOG_ROOT) / "pd_split")
    return run_service(plan, args.log_dir)


if __name__ == "__main__":
    sys.exit(main())
