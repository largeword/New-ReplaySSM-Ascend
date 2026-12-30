"""One isolated CANN functional simulator process. See docs/simulation.md."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

TARGET = "Ascend910_9391"
CASES = {
    "smoke": (1, 2, 32, 3),
    "dense7-tp2": (8, 24, 128, 7),
    "dense3-tp2": (8, 24, 128, 3),
    "dense7": (4, 12, 128, 7),
    "moe7": (4, 8, 128, 7),
    "dense3": (4, 12, 128, 3),
    "moe3": (4, 8, 128, 3),
}


def kernel_evidence(smoke):
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    binaries = {}
    for binary in cache.glob("*/*.npubin"):
        metadata = json.loads(binary.with_suffix(".json").read_text())
        if metadata["target"]["arch"] != TARGET or not binary.stat().st_size:
            raise RuntimeError(f"Wrong target or empty kernel binary: {binary}")
        binaries[str(binary.relative_to(cache))] = hashlib.sha256(binary.read_bytes()).hexdigest()
    required = {
        "_gdn_recoverssm_verify_kernel",
        "_prepare_commit_plan_kernel",
        "_compact_conv_state_kernel",
        "_gather_gdn_pending_state_kernel",
    }
    if smoke:
        required.update(
            {
                "precopy_mamba_align_fused_kernel",
                "_gather_ssm_states_kernel",
                "_scatter_ssm_states_kernel",
                "_materialize_gdn_pending_state_kernel",
                "_clear_gdn_pending_lens_kernel",
            }
        )
    names = {Path(k).stem for k in binaries}
    if not required.issubset(names) or not any(k.startswith("_commit_gdn_state") for k in names):
        raise RuntimeError(f"Incomplete compiled kernel evidence: {list(binaries)}")
    return binaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="smoke")
    parser.add_argument("--soc", choices=[TARGET], default=TARGET)
    args = parser.parse_args()
    runtime = Path(os.environ["LD_PRELOAD"]).resolve()
    if runtime.name != "libruntime_cmodel.so" or str(runtime) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("CANN functional runtime not loaded")
    if not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != "0":
        raise RuntimeError("Simulation needs Python assertions and compiled kernels")
    import torch
    import torch_npu  # noqa: F401
    import triton
    from torch_npu._init.core.runtime_lifecycle import _npu_shutdown
    from triton.backends.ascend.driver import NPUDriver

    from replayssm_ascend.kernels.runtime import init_device_properties_triton
    from tests.simulator.functional import check_boundary, check_precopy, check_state_io, run_case

    torch.npu.set_device("npu:0")
    reported = torch.npu.get_device_name(0)
    if reported != TARGET and not (reported == "Ascend910B4" and runtime.parent.parent.name == "dav_2201"):
        raise RuntimeError(f"Unexpected CANN simulator identity {reported} from {runtime}")

    # CANN 9.3 shares dav_2201 between A2/A3 and returns B4 via aclrtGetSocName.
    # Explicitly compile for A3. Preserve the actual simulated device identity.
    class A3CompilerDriver(NPUDriver):
        def get_current_target(self):
            return replace(super().get_current_target(), arch=TARGET)

    driver = A3CompilerDriver()
    reported_cores = driver.utils.get_device_core()
    # dav_2201 reports B4's core count to torch-npu even when the loaded
    # simulator has A3 geometry. Triton's launcher otherwise drops blocks
    # 40..47 of every 48-block step in A3-compiled kernels.
    if reported == "Ascend910B4":
        model = json.loads((Path(os.environ["CAMODEL_CONFIG_PATH"]) / "config_stars.json").read_text())["model_top"]
        simulator_cores = (model["num_aic"], model["num_aiv"])
        if simulator_cores != (24, 48):
            raise RuntimeError(f"Unexpected A3 simulator geometry: {simulator_cores}")
        driver.utils.get_device_core = lambda: simulator_cores
    triton.runtime.driver.set_active(driver)
    cores, ub = init_device_properties_triton()
    spec = CASES[args.case]
    result = {
        "case": args.case,
        "hk_hv_dim_d": spec,
        "runtime": str(runtime),
        "reported_soc": reported,
        "reported_vector_cores": reported_cores[1],
        "compile_target": TARGET,
        "vector_cores": cores,
        "ub_bytes": ub,
        "versions": {name: version(name) for name in ("torch", "torch-npu", "triton-ascend")},
    }
    print(json.dumps(result))
    result["metrics"] = run_case(*spec)
    if args.case == "smoke":
        print("forced boundary")
        check_boundary()
        print("precopy")
        check_precopy()
        print("state I/O")
        check_state_io()
        result["exact_checks"] = ["forced_boundary", "precopy", "state_io"]
    torch.npu.synchronize()
    result["binary_sha256"] = kernel_evidence(args.case == "smoke")
    torch.npu.empty_cache()
    _npu_shutdown()
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS {args.case}", flush=True)


if __name__ == "__main__":
    main()
    # The CANN 9.3 dav_2201 TmSim static destructor double-frees after normal
    # torch_npu cleanup. Only leave this isolated worker after explicit shutdown.
    sys.stderr.flush()
    os._exit(0)
