"""Check page guards without ever addressing beyond allocated host storage.

Each kernel sees three physical pages. IDs -1 and 3 land in allocated guard
pages if bounds checks regress, and the surrounding storage is checked exactly.
"""

import pytest
import torch

from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import (
    gather_gdn_pending_state,
    materialize_gdn_pending_state,
    reset_gdn_pending_state,
)
from replayssm_ascend.kernels.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from replayssm_ascend.layout import GDNReplayLayout


@pytest.fixture(params=[torch.int32, torch.int64])
def indices(request):
    return torch.tensor([-1, 0, 2, 3, 1], dtype=request.param).repeat_interleave(2)[::2]


def test_gather_masks_guard_pages_but_reads_page_zero(indices):
    storage = torch.randn(5, 1040)
    original = storage.clone()
    state = storage[1:-1, :1031]  # force a partial second tile and page padding
    mask = torch.tensor([True, True, True, True, False])
    result = gather_ssm_states(state, indices, mask)
    expected = torch.zeros_like(result)
    expected[1:3] = state[[0, 2]]
    assert torch.equal(result, expected)
    assert torch.equal(storage, original)


@pytest.mark.parametrize("deferred", [False, True])
def test_scatter_preserves_guard_pages_and_unselected_headers(indices, deferred):
    storage = torch.randn(5, 1040)
    state = storage[1:-1, :1031]
    headers = torch.full((5, 8), 2, dtype=indices.dtype)
    source = torch.randn(5, 1040)[:, :1031]
    expected = storage.clone()
    expected_headers = headers.clone()
    for row, page in enumerate(indices.tolist()):
        if 0 <= page < 3 and (page > 0 or not deferred):
            expected[page + 1, :1031] = source[row]
            if deferred:
                expected_headers[page + 1, 0] = 0

    scatter_ssm_states_(state, indices, source, pending_lens=headers[1:-1, 0] if deferred else None)
    assert torch.equal(storage, expected)
    assert torch.equal(headers, expected_headers)


def test_pending_gather_and_materialize_ignore_guard_and_null_pages(indices):
    layout = GDNReplayLayout(2, 3, 8, 8, 1)
    storage = torch.full((5, *layout.storage_shape), 1.0)
    pending, records, keys = layout.unpack(storage)
    pending.fill_(1)
    # A single record with unit correction, key and decay increments every element.
    checkpoints = torch.arange(5, dtype=torch.float32)[:, None, None, None].expand(5, 2, 8, 8).clone()
    original = checkpoints.clone()
    raw_before = storage.view(torch.int32).clone()
    state = checkpoints[1:-1]
    kwargs = {"spec_query_len": layout.query_len, "replay_capacity": layout.capacity, "replay_keys": keys[1:-1]}
    gathered = gather_gdn_pending_state(
        state,
        indices,
        torch.ones_like(indices, dtype=torch.bool),
        replay_state=records[1:-1],
        pending_lens=pending[1:-1],
        **kwargs,
    )
    expected = torch.zeros_like(gathered)
    expected[2] = original[3] + 1
    expected[4] = original[2] + 1
    assert torch.equal(gathered, expected)
    assert torch.equal(checkpoints, original)
    assert torch.equal(storage.view(torch.int32), raw_before)

    materialize_gdn_pending_state(state, records[1:-1], pending[1:-1], indices, **kwargs)
    original[2:4] += 1
    raw_before[2:4, 0] = 0
    assert torch.equal(checkpoints, original)
    assert torch.equal(storage.view(torch.int32), raw_before)


@pytest.mark.parametrize("filtered", [False, True])
def test_header_clear_respects_both_page_bounds_and_export_offsets(indices, filtered):
    headers = torch.full((5, 8), 2, dtype=indices.dtype)
    expected = headers.clone()
    expected[3, 0] = 0
    if not filtered:
        expected[2, 0] = 0
    offsets = torch.tensor([1, 1, 1, 1, 0], dtype=indices.dtype) if filtered else None
    reset_gdn_pending_state(headers[1:-1, 0], indices, valid_offsets=offsets)
    assert torch.equal(headers, expected)
