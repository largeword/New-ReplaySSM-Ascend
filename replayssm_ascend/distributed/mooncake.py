# SPDX-License-Identifier: Apache-2.0
"""Validate packed GDN shards before Mooncake creates any transfer addresses."""

from functools import wraps


def check_layout(worker, remote, entries, remote_tp):
    if worker.tp_size != remote_tp or len(remote.metadata_by_pcp_rank) != 1:
        raise ValueError("ReplaySSM requires matching P/D TP and PCP=1")
    for local_idx, remote_idx in entries:
        local_shapes = worker.block_shapes[local_idx]
        remote_shapes = remote.block_shapes[remote_idx]
        if (
            len(local_shapes) != 3
            or list(map(tuple, local_shapes)) != list(map(tuple, remote_shapes))
            or tuple(worker.block_lens[local_idx]) != tuple(remote.block_lens[remote_idx])
        ):
            raise ValueError("ReplaySSM P/D convolution, checkpoint or replay geometry mismatch")


def install_transfer(module):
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
        if spec.mamba_type == module.MambaAttentionBackendEnum.GDN_ATTN:
            check_layout(self, remote_metadata, transfer_entries_by_layer, remote_tp_size)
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
