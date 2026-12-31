# SPDX-License-Identifier: Apache-2.0
"""Validate packed GDN shards before Mooncake creates any transfer addresses."""

from functools import wraps
from math import prod

from ..integration.model import gdn_replay_layout_from_config, use_gdn_deferred_flush


def check_layout(worker, remote, entries, remote_tp, spec):
    if remote_tp < 1 or worker.tp_size != remote_tp or worker.pcp_size != 1 or len(remote.metadata_by_pcp_rank) != 1:
        raise ValueError("ReplaySSM requires matching P/D TP and PCP=1")
    if len(spec.shapes) != 3 or len(spec.dtypes) != 3:
        raise ValueError("ReplaySSM requires all three GDN components for Mooncake transfer")
    lengths = tuple(prod(shape) * dtype.itemsize for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True))
    for local_idx, remote_idx in entries:
        # Different page padding is valid as long as each component fits.
        for peer, idx in ((worker, local_idx), (remote, remote_idx)):
            strides = peer.block_strides[idx]
            if (
                tuple(map(tuple, peer.block_shapes[idx])) != spec.shapes
                or tuple(peer.block_lens[idx]) != lengths
                or len(strides) != 3
                or any(stride < size for stride, size in zip(strides, lengths, strict=True))
            ):
                raise ValueError("ReplaySSM P/D convolution, checkpoint or replay geometry mismatch")


def install_transfer(module):
    # Upstream omits its decoder-local scratch component during registration.
    # Our third component is persistent, including the pending count and keys.
    persistent_spec = getattr(module, "_persistent_mamba_transfer_spec", None)
    if persistent_spec is not None:
        import torch

        @wraps(persistent_spec)
        def transfer_spec(spec, config):
            if spec.mamba_type != module.MambaAttentionBackendEnum.GDN_ATTN or not use_gdn_deferred_flush(config):
                return persistent_spec(spec, config)
            if (
                len(spec.shapes) != 3
                or spec.shapes[2] != gdn_replay_layout_from_config(config).storage_shape
                or spec.dtypes != (torch.bfloat16, torch.float32, torch.float32)
            ):
                raise ValueError("ReplaySSM requires BF16 convolution, FP32 checkpoint and packed FP32 replay page")
            return spec

        module._persistent_mamba_transfer_spec = transfer_spec

    cls = module.MooncakeTransferAddressMixin
    original = cls._append_mamba_transfer_addresses

    @wraps(original)
    def checked(
        self,
        spec,
        remote_pcp_rank,
        remote_tp_rank,
        remote_tp_size,
        transfer_entries_by_layer,
        remote_metadata,
        src_list,
        dst_list,
        length_list,
    ):
        if spec.mamba_type == module.MambaAttentionBackendEnum.GDN_ATTN and use_gdn_deferred_flush(self.vllm_config):
            check_layout(self, remote_metadata, transfer_entries_by_layer, remote_tp_size, spec)
        return original(
            self,
            spec,
            remote_pcp_rank,
            remote_tp_rank,
            remote_tp_size,
            transfer_entries_by_layer,
            remote_metadata,
            src_list,
            dst_list,
            length_list,
        )

    cls._append_mamba_transfer_addresses = checked
