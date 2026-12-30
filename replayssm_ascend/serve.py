"""Foreground service launcher. Planning and configuration use the standard library."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from importlib import metadata
from pathlib import Path

from . import _LAUNCH_ENV, _launched_variant
from .config import DEFAULT_CONFIG, ROLES, VARIANTS, load_config, serve_argv

_ASCEND_PLUGINS = ("ascend", "ascend_model", "ascend_model_loader", "ascend_kv_connector", "ascend_service_profiling")


def _cache_key(config: dict, variant: str, role: str) -> str:
    # The outer vLLM graph cache may otherwise reuse a graph captured with a different plugin.
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode())
    for dist in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton-ascend"):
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


def service_plan(config: dict, variant: str, role: str, base: dict[str, str]) -> dict:
    """Expose only launch variables, never the full inherited environment."""
    argv = serve_argv(config, variant)
    key = _cache_key(config, variant, role)
    cache_base = Path(base.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    vllm_cache = Path(base.get("VLLM_CACHE_ROOT") or cache_base / "vllm").expanduser()
    triton_cache = Path(base.get("TRITON_CACHE_DIR") or cache_base / "triton").expanduser()
    plugins = [item.strip() for item in base.get("VLLM_PLUGINS", "").split(",")]
    plugins = [name for name in plugins if name and name != "replayssm_ascend"]
    plugins.extend(_ASCEND_PLUGINS)
    env = {
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, config["devices"])),
        "VLLM_CACHE_ROOT": str(vllm_cache / "replayssm" / key),
        "TRITON_CACHE_DIR": str(triton_cache / "replayssm" / key),
    }
    if variant != "native":
        plugins.append("replayssm_ascend")
        env["REPLAYSSM_VARIANT"] = variant
    env["VLLM_PLUGINS"] = ",".join(dict.fromkeys(plugins))
    return {"variant": variant, "role": role, "config": config, "vllm_argv": argv, "env": env}


def _preflight(variant: str) -> None:
    missing = [name for name in ("torch_npu", "vllm_ascend") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Ascend runtime missing {', '.join(missing)}. Use the NPU environment or pass --plan.")
    if variant != "native":
        entries = metadata.entry_points(group="vllm.general_plugins", name="replayssm_ascend")
        if len(entries) != 1 or next(iter(entries)).value != "replayssm_ascend.plugin:register":
            raise RuntimeError("install the ReplaySSM package in this interpreter so spawned workers load its plugin")


def run_service(plan: dict) -> int:
    os.environ.pop(_LAUNCH_ENV, None)
    os.environ.pop("REPLAYSSM_VARIANT", None)
    os.environ.update(plan["env"])
    _preflight(plan["variant"])
    if plan["variant"] != "native":
        os.environ[_LAUNCH_ENV] = "1"
    try:
        return _run_vllm(plan)
    finally:
        os.environ.pop(_LAUNCH_ENV, None)


def _run_vllm(plan: dict) -> int:
    if plan["variant"] != "native":
        # Ascend can load its platform validator before vLLM invokes general plugins.
        from .plugin import register

        register()
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        raise RuntimeError(f"expected Ascend, vLLM selected {current_platform.device_type!r}")
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = ["vllm", *plan["vllm_argv"]]
    return vllm_main() or 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", choices=VARIANTS, default="candidate")
    parser.add_argument("--role", choices=ROLES, default="fused")
    parser.add_argument("--model", help="override the checkpoint path or model ID")
    parser.add_argument("--mtp", choices=(3, 7), type=int)
    parser.add_argument("--eager", action="store_true", help="disable graph capture for this launch")
    parser.add_argument("--plan", action="store_true", help="print the resolved JSON launch plan and exit")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, role=args.role, model=args.model, mtp=args.mtp, eager=args.eager)
        plan = service_plan(config, args.variant, args.role, dict(os.environ))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    print("[replayssm] " + json.dumps(plan, sort_keys=True), flush=True)
    return run_service(plan)


if __name__ == "__main__":
    sys.exit(main())
elif __name__ == "__mp_main__" and _launched_variant() in ("candidate", "immediate"):
    # Spawn runs this module before importing the worker target. The general plugin
    # entry point remains responsible for workers launched from other entry points.
    from .plugin import register

    register()
