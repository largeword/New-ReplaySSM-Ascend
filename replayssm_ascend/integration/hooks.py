# SPDX-License-Identifier: Apache-2.0
"""Bind the deferred layout to Ascend's GDN hooks in candidate processes."""

import logging
from functools import wraps

from .. import _launched_variant
from ..config import defer_flush_enabled
from ..layout import GDNReplayLayout
from .model import bind_layer
from .release import verify_module

log = logging.getLogger("replayssm_ascend")


def install_ascend_config(module):
    # Ascend forwards additional_config to a strict Pydantic dataclass.
    # Consume only our keyword, leaving VllmConfig intact for worker cache planning.
    original = module.AscendConfig.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        if "replayssm_config" in kwargs:
            enabled = defer_flush_enabled(kwargs.pop("replayssm_config"))
            if enabled != (_launched_variant() == "candidate"):
                raise ValueError("replayssm_config.defer_flush conflicts with the launched ReplaySSM variant")
        original(self, *args, **kwargs)

    module.AscendConfig.__init__ = init


def refresh_model_alias(module):
    from vllm_ascend.models import qwen_gdn_recoverssm as model

    module.gdn_mamba_state_shape_from_config = model.gdn_mamba_state_shape_from_config


def refresh_validator(module):
    from vllm_ascend.models import qwen_gdn_recoverssm as model

    module.validate_qwen_gdn_recoverssm = model.validate_qwen_gdn_recoverssm


def install_qwen(module):
    from vllm_ascend.device.device_config import get_ascend_device_type

    if get_ascend_device_type().name != "A3":
        raise RuntimeError("ReplaySSM requires an A3 build of vLLM-Ascend")
    from vllm_ascend.attention import gdn

    verify_module(gdn)
    try:
        from ..attention.gdn import _forward_core
    except ImportError as exc:
        if exc.name != gdn.__name__:
            raise
        raise RuntimeError(f"Incompatible Ascend module {gdn.__name__}: {exc}") from exc

    refresh_model_alias(module)
    target = module._GDN_PATCH_TARGET
    original = target.__init__
    shape = target.get_state_shape
    core = target._forward_core
    if core is not module.AscendGatedDeltaNetAttention._forward_core:
        raise RuntimeError("An incompatible plugin replaced Qwen GDN forward")

    @wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        bind_layer(self)

    @wraps(shape)
    def state_shape(self):
        layout = getattr(self, "_gdn_replay_layout", None)
        result = shape(self)
        if layout is None:
            return result
        if len(result) != 3 or not isinstance(layout, GDNReplayLayout):
            raise ValueError("GDN replay descriptor not initialized")
        return (*result[:2], layout.storage_shape)

    @wraps(core)
    def forward(self, *args, **kwargs):
        if getattr(self, "_gdn_replay_layout", None) is None:
            return core(self, *args, **kwargs)
        return _forward_core(self, *args, **kwargs)

    target.__init__ = init
    target.get_state_shape = state_shape
    target._forward_core = forward


def get_context(self):
    from ..attention.recoverssm_gdn import GDNRecoverSSMCommitContext

    layers = self.vllm_config.compilation_config.static_forward_context
    if self._context is None:
        context = GDNRecoverSSMCommitContext.create(
            [layers[name] for name in self.layer_names],
            spec_query_len=self.num_spec + 1,
            max_num_reqs=max(self.vllm_config.scheduler_config.max_num_seqs, self._ones.shape[0]),
        )
        log.info(
            "ReplaySSM commit_context=%s layers=%d layout=%s",
            type(context).__module__,
            len(context.layer_caches),
            context.layer_caches[0].replay_layout,
        )
        self._context = context
    else:
        # These addresses are also captured in MRv2 copy and graph state.
        # Replacing just the Python views would leave captured writes stale.
        for name, cache in zip(self.layer_names, self._context.layer_caches, strict=True):
            if not cache.matches(layers[name]):
                raise RuntimeError(f"GDN cache rebound for {name}; rebuild MRv2 metadata and recapture graphs")
    return self._context


def install_metadata(module):
    metadata = module.AscendGDNRecoverSSMMetadata
    builder = module.AscendGDNRecoverSSMMetadataBuilder
    original_commit = metadata.commit_recoverssm_state
    original_context = builder._get_context

    @wraps(original_context)
    def context(self):
        layers = self.vllm_config.compilation_config.static_forward_context
        if getattr(layers[self.layer_names[0]], "_gdn_replay_layout", None) is None:
            return original_context(self)
        return get_context(self)

    @wraps(original_commit)
    def commit_recoverssm_state(self, num_accepted_tokens):
        if not getattr(self.recoverssm_context, "defer_flush", False):
            return original_commit(self, num_accepted_tokens)
        commit = self.recoverssm_commit
        if commit is None:
            return None
        n = self.num_spec_decodes
        # The builder counts speculative tokens before padding graph buffers.
        # A short verify can leave stale records beyond that count even when
        # the row fits in the maximum speculative window.
        self.recoverssm_context.commit(
            num_accepted_tokens,
            commit.state_indices[:n, 0],
            commit.query_start_loc[: n + 1],
            request_indices=commit.request_indices,
            block_table=commit.block_table,
            num_computed_tokens=commit.num_computed_tokens,
            mamba_block_size=commit.block_size,
            num_tokens=self.num_spec_decode_tokens,
        )
        if commit.block_table is None:
            return None
        return module.RecoverSSMPostprocessMetadata(
            num_spec_decodes=n,
            request_indices=commit.request_indices,
            block_table=commit.block_table,
            num_computed_tokens=commit.num_computed_tokens,
            block_size=commit.block_size,
        )

    metadata.commit_recoverssm_state = commit_recoverssm_state
    builder._get_context = context
