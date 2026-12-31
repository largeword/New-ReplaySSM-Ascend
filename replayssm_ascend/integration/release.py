# SPDX-License-Identifier: Apache-2.0
"""Check the live Ascend interfaces used by the deferred ReplaySSM hooks."""

from inspect import signature
from operator import attrgetter

# Positional arguments passed by the integration, including self on unbound
# methods. Bind calls, not entire signatures, so optional additions are fine.
_CALLS = {
    "models.qwen_gdn_recoverssm": {
        "_uses_gdn_recoverssm": 1,
        "gdn_mamba_state_shape_from_config": 1,
        "validate_qwen_gdn_recoverssm": 1,
    },
    "patch.platform.patch_replayssm_config": {"validate_qwen_gdn_recoverssm": 1},
    "models.qwen3_5_vl": {"gdn_mamba_state_shape_from_config": 1},
    "attention.gdn_recoverssm_metadata": {
        "AscendGDNRecoverSSMMetadata.commit_recoverssm_state": 2,
        "AscendGDNRecoverSSMMetadataBuilder._get_context": 1,
    },
    "patch.worker.patch_qwen3_5": {
        "_GDN_PATCH_TARGET.get_state_shape": 1,
        "_GDN_PATCH_TARGET._forward_core": 5,
        "AscendGatedDeltaNetAttention._forward_core": 5,
    },
    "attention.gdn": {
        "ensure_gdn_checkpoint_workspace": 2,
        "run_gdn_checkpoint_prefill": 9,
        "record_attention_compute_start": 0,
    },
    "worker.v2.model_states.mamba_hybrid": {
        "AscendMambaHybridModelState.initialize_kv_cache": 3,
        "AscendMambaHybridModelState._ensure_align_ctx": 4,
    },
    "distributed.kv_transfer.kv_p2p.mooncake.base_worker": {
        "MooncakeTransferAddressMixin._append_mamba_transfer_addresses": 10,
    },
}


def verify_module(module):
    """Inspect after normal module execution, before replacing any methods."""
    name = module.__name__.removeprefix("vllm_ascend.")
    if name == "ascend_config" and not isinstance(getattr(module, "AscendConfig", None), type):
        raise RuntimeError(f"Incompatible Ascend module {module.__name__}: expected class AscendConfig")
    for path, count in _CALLS.get(name, {}).items():
        try:
            target = attrgetter(path)(module)
            if not callable(target):
                raise TypeError("not callable")
            try:
                parameters = signature(target)
            except (TypeError, ValueError):
                # Some extension callables do not expose a Python signature.
                continue
            parameters.bind(*([None] * count))
        except (AttributeError, TypeError) as exc:
            raise RuntimeError(
                f"Incompatible Ascend module {module.__name__}: {path} must accept {count} positional arguments ({exc})"
            ) from exc
