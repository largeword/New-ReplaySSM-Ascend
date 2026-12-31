# SPDX-License-Identifier: Apache-2.0
"""Opt-in bootstrap. General plugin imports must work even on CPU-only hosts."""

import importlib.util
import os
import sys
from importlib import import_module, metadata
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
from threading import RLock

from . import _launched_variant
from ._revision import git_commit
from .integration.release import verify_module

# Apply callbacks only after the native module has installed its own patches.
# The alias callbacks also handle engine-core processes that loaded Ascend first.
_MOONCAKE = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker"
_HOOKS = {
    "vllm_ascend.ascend_config": "integration.hooks.install_ascend_config",
    "vllm_ascend.models.qwen_gdn_recoverssm": "integration.model.install_descriptors",
    "vllm_ascend.patch.platform.patch_replayssm_config": "integration.hooks.refresh_validator",
    "vllm_ascend.models.qwen3_5_vl": "integration.hooks.refresh_model_alias",
    "vllm_ascend.attention.gdn_recoverssm_metadata": "integration.hooks.install_metadata",
    "vllm_ascend.patch.worker.patch_qwen3_5": "integration.hooks.install_qwen",
    "vllm_ascend.worker.v2.model_states.mamba_hybrid": "worker.precopy.install_worker",
    _MOONCAKE: "distributed.mooncake.install_transfer",
}
_lock = RLock()
_active = None


def _active_hooks():
    split = os.environ.get("REPLAYSSM_ROLE") in ("prefill", "decode")
    return tuple(name for name in _HOOKS if split or name != _MOONCAKE)


def _module_path(root, fullname):
    return root.joinpath(*fullname.split(".")[1:]).with_suffix(".py")


def verify_release(root):
    # A renamed hook module would never reach the finder. Check only the
    # required paths here, without importing the NPU stack ahead of vLLM.
    for name in _active_hooks():
        path = _module_path(root, name)
        if not path.is_file():
            raise RuntimeError(f"Incompatible Ascend module {name}: missing hook target {path}")


def _preflight():
    if metadata.version("vllm").split("+")[0] != "0.34.0":
        raise RuntimeError("ReplaySSM requires vLLM 0.34.0")
    spec = importlib.util.find_spec("vllm_ascend")
    if spec is None or not spec.origin:
        raise RuntimeError("vllm-ascend is required for ReplaySSM")
    root = Path(spec.origin).resolve().parent
    verify_release(root)
    return root


def _apply(module):
    if getattr(module, "_replayssm_installed", False):
        return
    verify_module(module)
    path, name = _HOOKS[module.__name__].rsplit(".", 1)
    callback = getattr(import_module(f"replayssm_ascend.{path}"), name)
    callback(module)
    module._replayssm_installed = True


class _Loader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        _apply(module)


class _Finder:
    """Use the normal file loader for the hooks applicable to this service."""

    def __init__(self, root):
        self.root = root
        self.hooks = _active_hooks()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.hooks:
            return None
        spec = PathFinder.find_spec(fullname, path)
        expected = _module_path(self.root, fullname)
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
            raise ImportError(f"Unexpected ReplaySSM integration path for {fullname}, expected {expected}")
        spec.loader = _Loader(fullname, spec.origin)
        return spec


def register():
    """Install hooks once per candidate interpreter. Plain vLLM remains untouched."""
    global _active
    variant = _launched_variant()
    with _lock:
        if _active is not None:
            if variant != _active:
                raise RuntimeError("Changing the ReplaySSM variant requires a fresh service process")
            return
        if variant == "native":
            return
        if variant != "candidate":
            raise ValueError(f"Unknown ReplaySSM variant {variant!r}")
        root = _preflight()
        finder = _Finder(root)
        sys.meta_path.insert(0, finder)
        try:
            for name in finder.hooks:
                module = sys.modules.get(name)
                if module is not None:
                    _apply(module)
        except BaseException:
            sys.meta_path.remove(finder)
            raise
        _active = variant
        # Registration precedes vLLM's logging setup, including on spawn.
        print(
            f"ReplaySSM pid={os.getpid()} variant={variant} plugin={__file__} "
            f"ascend={root} ascend_commit={git_commit(root.parent)}",
            flush=True,
        )
