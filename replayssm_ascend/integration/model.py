# SPDX-License-Identifier: Apache-2.0
"""Extend the pinned Ascend GDN descriptors before KV planning."""

from functools import wraps

from replayssm_ascend import _launched_variant
from replayssm_ascend.config import defer_flush_enabled
from replayssm_ascend.layout import GDNReplayLayout


def use_gdn_deferred_flush(config):
    if _launched_variant() != "candidate":
        return False
    from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm

    if not _uses_gdn_recoverssm(config):
        return False
    replay = (config.additional_config or {}).get("replayssm_config")
    return replay is not None and defer_flush_enabled(replay)


def gdn_replay_layout_from_config(config):
    hf = config.model_config.hf_text_config
    tp = config.parallel_config.tensor_parallel_size
    if tp <= 0 or hf.linear_num_value_heads % tp or hf.linear_num_key_heads % tp:
        raise ValueError("Tensor parallelism must divide both GDN head counts")
    return GDNReplayLayout(
        hf.linear_num_value_heads // tp,
        config.speculative_config.num_speculative_tokens,
        hf.linear_value_head_dim,
        hf.linear_key_head_dim,
        hf.linear_num_key_heads // tp,
    )


def validate_deferred(config):
    if config.cache_config.mamba_ssm_cache_dtype != "float32":
        raise ValueError("Deferred ReplaySSM requires explicit FP32 SSM checkpoints")
    transfer = config.kv_transfer_config
    if transfer is not None and (
        transfer.kv_connector not in ("MooncakePullConnector", "MooncakeConnectorV2")
        or getattr(transfer, "kv_connector_module_path", None) is not None
        or (transfer.kv_connector_extra_config or {}).get("use_layerwise", False)
    ):
        raise ValueError("Deferred ReplaySSM only supports Mooncake pull")
    return gdn_replay_layout_from_config(config)


def install_descriptors(module):
    original = module.gdn_mamba_state_shape_from_config
    validate = module.validate_qwen_gdn_recoverssm

    @wraps(original)
    def shape(config):
        shapes = original(config)
        if use_gdn_deferred_flush(config):
            if len(shapes) != 3:
                raise RuntimeError("Missing ReplaySSM cache descriptor")
            return (*shapes[:2], validate_deferred(config).storage_shape)
        return shapes

    @wraps(validate)
    def check(config):
        validate(config)
        if use_gdn_deferred_flush(config):
            validate_deferred(config)

    module.gdn_mamba_state_shape_from_config = shape
    module.validate_qwen_gdn_recoverssm = check


def bind_layer(layer):
    if not getattr(layer, "use_gdn_recoverssm", False):
        return
    config = layer.vllm_config
    if use_gdn_deferred_flush(config):
        layer._gdn_replay_layout = validate_deferred(config)


def bound_views(layer):
    """Cache views only while bound to the same physical page layout."""
    storage = layer.kv_cache[2]
    layout = layer._gdn_replay_layout
    key = (storage.data_ptr(), storage.shape, storage.stride(), storage.dtype, storage.device, layout)
    cached = getattr(layer, "_replay_views", None)
    if cached is None or cached[0] != key:
        cached = (key, layout.unpack(storage))
        layer._replay_views = cached
    return cached[1]
