"""Start services from a clean checkout with no installed ReplaySSM distribution."""

import shutil
import subprocess
import venv
from pathlib import Path

import pytest

from tests.unit.test_release import release_tree

ROOT = Path(__file__).resolve().parents[2]

# In spawned children, unpickling the target imports vLLM before the target runs.
# Probe at that first import so a late registration inside the worker cannot pass.
VLLM_INIT = """
import os
import sys
from importlib import metadata
from pathlib import Path

assert not metadata.entry_points(group="vllm.general_plugins", name="replayssm_ascend")
try:
    metadata.distribution("replayssm-ascend")
except metadata.PackageNotFoundError:
    pass
else:
    raise AssertionError("ReplaySSM distribution leaked into the source-only test")

from vllm_ascend.models import qwen_gdn_recoverssm as gdn

shape = gdn.gdn_mamba_state_shape_from_config
if os.environ["EXPECTED_VARIANT"] == "candidate":
    from types import SimpleNamespace as NS
    from replayssm_ascend.integration.model import use_gdn_deferred_flush

    cfg = NS(
        cache_config=NS(use_replayssm=True),
        speculative_config=NS(num_speculative_tokens=7),
        model_config=NS(hf_text_config=NS(model_type="qwen3_5_text")),
        additional_config={},
    )
    assert use_gdn_deferred_flush(cfg)
    cfg.cache_config.use_replayssm = False
    assert not use_gdn_deferred_flush(cfg)
    plugin = sys.modules["replayssm_ascend.plugin"]
    assert Path(plugin.__file__).resolve() == Path("replayssm_ascend/plugin.py").resolve()
    assert plugin._active == "candidate"
    assert "replayssm_ascend" not in os.environ["VLLM_PLUGINS"].split(",")
    assert gdn._replayssm_installed and not hasattr(shape.__wrapped__, "__wrapped__")
    plugin.register()
    assert shape is gdn.gdn_mamba_state_shape_from_config
    assert sum(isinstance(f, plugin._Finder) for f in sys.meta_path) == 1
else:
    assert "replayssm_ascend" not in sys.modules
    assert "_REPLAYSSM_ASCEND_LAUNCH" not in os.environ
    assert not getattr(gdn, "_replayssm_installed", False)
"""

VLLM_CLI = """
import multiprocessing as mp
import os
from pathlib import Path

def run(role):
    Path(role).write_text(str(os.getpid()))
    children = {"server": ["engine"], "engine": ["worker0", "worker1"]}.get(role, ())
    processes = [mp.get_context("spawn").Process(target=run, args=(name,)) for name in children]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0

def main():
    run("server")

if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize("role", ["fused", "prefill", "decode"])
@pytest.mark.parametrize("variant", ["native", "candidate"])
def test_source_checkout_bootstraps_nested_spawn(tmp_path, role, variant):
    checkout = tmp_path / "checkout"
    for directory in ("replayssm_ascend", "configs", "scripts"):
        shutil.copytree(ROOT / directory, checkout / directory, ignore=shutil.ignore_patterns("__pycache__"))

    # A plain -S flag would be lost when the launcher execs sys.executable.
    runtime = tmp_path / "runtime"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(runtime)
    site = next((runtime / "lib").glob("python*/site-packages"))
    # A compatible vendor build must not fail a release-number check.
    dist = site / "vllm-0.99.0+vendor.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: vllm\nVersion: 0.99.0+vendor\n")
    (site / "torch_npu.py").touch()
    (site / "torch.py").write_text("dtype = object\n")
    device = release_tree(site) / "device"
    device.mkdir()
    (device / "hardware_profile.py").write_text("HardwareCapability = get_current_hardware_profile = None\n")
    vllm = site / "vllm"
    cli = vllm / "entrypoints/cli"
    cli.mkdir(parents=True)
    (vllm / "__init__.py").write_text(VLLM_INIT)
    (vllm / "platforms.py").write_text(
        "from types import SimpleNamespace\ncurrent_platform = SimpleNamespace(device_type='npu')\n"
    )
    (cli / "main.py").write_text(VLLM_CLI)

    result = subprocess.run(
        ["/bin/bash", checkout / "scripts/install_serve.sh", "--role", role, "--variant", variant],
        env={"PATH": str(runtime / "bin"), "HOME": str(tmp_path), "EXPECTED_VARIANT": variant},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    logs = "".join(p.read_text() for p in checkout.rglob("*.log"))
    assert result.returncode == 0, result.stderr + logs
    if variant == "candidate":
        assert logs.count("vllm_version=0.99.0+vendor") >= 4
    assert len({(checkout / name).read_text() for name in ("server", "engine", "worker0", "worker1")}) == 4
    assert not list(checkout.glob("*.egg-info"))
