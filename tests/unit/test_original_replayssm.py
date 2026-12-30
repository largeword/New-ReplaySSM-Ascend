"""A plain vllm serve process must retain Ascend's own ReplaySSM implementation."""

import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("variant", [None, "candidate", "native"])
def test_original_replayssm_without_launcher(tmp_path, variant):
    from tests.unit.test_release import release_tree

    release_tree(tmp_path)
    env = os.environ.copy()
    for name in ("_REPLAYSSM_ASCEND_LAUNCH", "REPLAYSSM_VARIANT", "VLLM_PLUGINS"):
        env.pop(name, None)
    if variant:
        env["REPLAYSSM_VARIANT"] = variant
    # The platform patch rebuilds VllmConfig in place. Keep that global state
    # in a fresh interpreter outside the checkout, using installed entry points.
    subprocess.run([sys.executable, "-I", __file__], cwd=tmp_path, env=env, check=True, timeout=120)


def _probe_original_cli():
    import torch
    from vllm.config import VllmConfig
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.plugins import load_general_plugins
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    load_general_plugins()
    # Check discovery actually happened. Importing the plugin here would mask
    # a missing package entry point.
    plugin = sys.modules["replayssm_ascend.plugin"]
    assert plugin._active is None
    assert not any(isinstance(finder, plugin._Finder) for finder in sys.meta_path)

    # Use unmodified release code for both the platform selector and the GDN
    # descriptor. Only hardware probing and unrelated model routes are stubbed.
    sys.path.insert(0, str(Path.cwd()))
    sys.modules["vllm_ascend.device.hardware_profile"] = NS(
        HardwareCapability=NS(GDN_COMPATIBILITY=0),
        get_current_hardware_profile=lambda: NS(supports=lambda _: False),
    )
    sys.modules["vllm_ascend.models.glm5next.recoverssm_config"] = NS(
        is_glm_recoverssm_model=lambda _: False, validate_glm_recoverssm=None
    )
    sys.modules["vllm_ascend.models.kimi_k3.recoverssm_config"] = NS(
        use_request_indexed_kda_recoverssm=lambda _: False, validate_request_indexed_kda_recoverssm=None
    )
    from vllm_ascend.models import qwen_gdn_recoverssm as gdn
    from vllm_ascend.patch.platform import patch_replayssm_config as platform

    assert VllmConfig.validate_mamba_cached_kernel is platform.validate_mamba_cached_kernel
    assert platform.validate_qwen_gdn_recoverssm is gdn.validate_qwen_gdn_recoverssm
    for module in (gdn, platform):
        assert not getattr(module, "_replayssm_installed", False)

    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    profiles = [
        ("/mnt/share/weight/Qwen3.8-27B", "qwen3_5_text", 48, 2, "qwen3_5_mtp"),
        ("Qwen/Qwen3.8-27B", "qwen3_5_text", 48, 4, "mtp"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_moe_text", 32, 4, "mtp"),
    ]
    for (model, model_type, heads, tp, method), depth, flag in product(profiles, (3, 7), ([], ["--use-replayssm"])):
        args = parser.parse_args(
            [
                "serve",
                model,
                "--tensor-parallel-size",
                str(tp),
                "--speculative-config",
                json.dumps({"method": method, "num_speculative_tokens": depth}),
                "--dtype",
                "bfloat16",
                "--mamba-cache-dtype",
                "bfloat16",
                "--mamba-ssm-cache-dtype",
                "float32",
                "--enable-prefix-caching",
                *flag,
            ]
        )
        assert args.use_replayssm is bool(flag)
        cfg = NS(
            cache_config=NS(
                use_replayssm=args.use_replayssm,
                mamba_cache_dtype=args.mamba_cache_dtype,
                mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
                enable_prefix_caching=args.enable_prefix_caching,
                mamba_cache_mode="align",
            ),
            parallel_config=NS(
                tensor_parallel_size=args.tensor_parallel_size,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            model_config=NS(
                dtype=torch.bfloat16,
                hf_text_config=NS(
                    model_type=model_type,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                    linear_num_key_heads=16,
                    linear_num_value_heads=heads,
                    linear_conv_kernel_dim=4,
                ),
            ),
            mamba_config=NS(enable_stochastic_rounding=False),
            speculative_config=NS(**args.speculative_config),
            kv_transfer_config=None,
        )
        VllmConfig.validate_mamba_cached_kernel(cfg)
        assert cfg.cache_config.use_kda_recoverssm is bool(flag)
        assert gdn._uses_gdn_recoverssm(cfg) is bool(flag)
        shapes = gdn.gdn_mamba_state_shape_from_config(cfg)
        assert shapes[2:] == (((heads // tp, depth + 1, 257),) if flag else ())
        assert gdn.gdn_mamba_state_dtype_from_config(cfg)[2:] == ((torch.float32,) if flag else ())


if __name__ == "__main__":
    _probe_original_cli()
