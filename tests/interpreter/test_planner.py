# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integer reference checks for the RecoverSSM commit planner."""

import pytest
import torch

from replayssm_ascend.kernels.mamba.prepare_commit_plan import (
    RECOVERSSM_FLUSH_REQUEST_GROUP_SIZE,
    prepare_commit_plan,
)


def assert_plan(plan, rows):
    expected = torch.tensor(rows, dtype=plan.dtype, device=plan.device).T
    batch = len(rows)
    torch.testing.assert_close(plan[:, :batch], expected, atol=0, rtol=0)
    torch.testing.assert_close(plan[1, :batch] + plan[2, :batch], plan[0, :batch], atol=0, rtol=0)
    assert not (plan[1, :batch].bool() & plan[2, :batch].bool()).any()
    torch.testing.assert_close(plan[:, batch:], torch.full_like(plan[:, batch:], -1), atol=0, rtol=0)


def test_prepare_commit_plan_clamps_accepted_prefix():
    indices = torch.tensor([1, 2, 3, 4, 0, 6], dtype=torch.int32)
    offsets = torch.tensor([0, 5, 7, 9, 11, 13, 13], dtype=torch.int32)
    counts = torch.tensor([9, 9, -1, 0, 2, 2], dtype=torch.int32)
    plan = torch.full((6, 8), -1, dtype=torch.int32)
    prepare_commit_plan(counts, indices, offsets, *plan.unbind(), spec_query_len=5, null_block_id=0)
    # Accepted, state-only, boundary, final page, boundary page, boundary prefix.
    assert_plan(plan, [(5, 5, 0, 1, 0, 0), (2, 2, 0, 2, 0, 0), *([(0, 0, 0, 0, 0, 0)] * 4)])


def test_prepare_commit_plan_routes_aligned_pages():
    indices = torch.tensor([1, 2, 3, 4, 0], dtype=torch.int32)
    offsets = torch.tensor([0, -1, 5, -1, 10, -1, 15, -1, 20, -1, 25], dtype=torch.int64)[::2]
    mapping = torch.tensor([1, -1, 3, -1, 0, -1, 4, -1, 2], dtype=torch.int32)[::2]
    counts = torch.tensor([2, 4, 4, 2, 0], dtype=torch.int32)
    computed = torch.tensor([1, 6, 6, 6, 6], dtype=torch.int32)
    table = torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42], [51, 52]], dtype=torch.int64)
    table = table.repeat_interleave(2, dim=1)[:, ::2]
    plan = torch.full((6, 6), -1, dtype=torch.int32)
    prepare_commit_plan(
        counts,
        indices,
        offsets,
        *plan.unbind(),
        spec_query_len=5,
        null_block_id=0,
        request_indices=mapping,
        block_table=table,
        num_computed_tokens=computed,
        mamba_block_size=8,
    )
    assert_plan(
        plan,
        [
            (4, 0, 4, 22, 21, 2),  # Crosses the boundary.
            (2, 0, 2, 41, 41, 2),  # Exactly ends at the boundary.
            (2, 2, 0, 11, 0, 7),  # No boundary page, with seven tokens to the next boundary.
            (0, 0, 0, 0, 0, 0),  # Zero acceptance.
            (0, 0, 0, 0, 0, 0),  # Null source page.
        ],
    )


@pytest.mark.parametrize("d", [1, 3, 7])
def test_deferred_plan_covers_every_pending_and_acceptance_length(d):
    # D=7: all 63 valid combinations, including zero acceptance and the
    # maximal 6 old + 8 current records. Reverse the sampler row mapping.
    pairs = [(pending, accepted) for pending in range(d) for accepted in range(d + 2)]
    batch = len(pairs)
    indices = torch.arange(1, batch + 1, dtype=torch.int32)
    starts = torch.arange(0, (batch + 1) * (d + 1), d + 1, dtype=torch.int32)
    counts = torch.tensor([c for _, c in reversed(pairs)], dtype=torch.int32)
    mapping = torch.arange(batch - 1, -1, -1, dtype=torch.int32)
    pending_storage = torch.zeros(batch + 1, 8, dtype=torch.int32)
    pending_storage[1:, 0] = torch.tensor([p for p, _ in pairs], dtype=torch.int32)
    plan = torch.full((9, batch), -1, dtype=torch.int32)
    prepare_commit_plan(
        counts,
        indices,
        starts,
        *plan[:6].unbind(),
        spec_query_len=d + 1,
        null_block_id=0,
        request_indices=mapping,
        pending_lens=pending_storage[:, 0],
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_threshold=d,
    )
    expected_flush = [p + c if c > 0 and p + c >= d else 0 for p, c in pairs]
    expected_pending = [p + c if c > 0 and p + c < d else 0 for p, c in pairs]
    torch.testing.assert_close(plan[6], torch.tensor(expected_flush, dtype=torch.int32))
    torch.testing.assert_close(plan[7], torch.tensor(expected_pending, dtype=torch.int32))
    torch.testing.assert_close(plan[8], torch.zeros_like(plan[8]))
    torch.testing.assert_close(plan[0], counts.flip(0))


def test_deferred_plan_separates_conv_and_ssm_boundary_lengths():
    # pending=3, accepted=3: threshold is not reached, but the 1024 boundary
    # requires SSM replay lengths 3+2 and 3+3; conv still uses 2 and 3.
    # Row 1 changes page without crossing a boundary and must also flush.
    indices = torch.tensor([1, 2, 0, 4], dtype=torch.int32)
    starts = torch.tensor([0, 8, 16, 24, 24], dtype=torch.int32)
    counts = torch.tensor([3, 1, 8, 8], dtype=torch.int32)
    pending = torch.tensor([0, 3, 2, 0, 4, 0, 0, 0, 0, 0], dtype=torch.int32)
    table = torch.tensor([[5, 6], [7, 8], [0, 0], [4, 9]], dtype=torch.int32)
    computed = torch.tensor([1022, 1, 0, 1], dtype=torch.int32)
    plan = torch.full((9, 4), -1, dtype=torch.int32)
    prepare_commit_plan(
        counts,
        indices,
        starts,
        *plan[:6].unbind(),
        spec_query_len=8,
        null_block_id=0,
        block_table=table,
        num_computed_tokens=computed,
        mamba_block_size=1024,
        pending_lens=pending,
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_threshold=7,
    )
    expected = torch.tensor(
        [
            [3, 0, 3, 6, 5, 2, 6, 0, 5],
            [1, 1, 0, 7, 0, 1023, 3, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    ).T
    torch.testing.assert_close(plan, expected)


@pytest.mark.parametrize("batch", [1, 127, 128, 129, 257])
@pytest.mark.parametrize("align_mode", [False, True])
def test_compact_flush_plan_matches_scalar_plan_across_groups(batch, align_mode):
    """Compact only live flush rows; repeated launches overwrite counts without reset."""
    group_size = RECOVERSSM_FLUSH_REQUEST_GROUP_SIZE
    groups = (batch + group_size - 1) // group_size
    indices = torch.arange(1, batch + 1, dtype=torch.int32)
    indices[::13] = 0
    starts = torch.arange(batch + 1, dtype=torch.int32) * 8
    mapping = torch.arange(batch - 1, -1, -1, dtype=torch.int32)
    counts = torch.arange(batch, dtype=torch.int32) % 9
    pending = torch.arange(3 * batch + 1, dtype=torch.int32) % 7
    computed = torch.arange(batch, dtype=torch.int32) % 16
    table = torch.arange(1, 3 * batch + 1, dtype=torch.int32).view(batch, 3)
    compact_plan = torch.full((9, batch + 3), -91, dtype=torch.int32)
    scalar_plan = torch.full_like(compact_plan, -91)
    compact_rows = torch.full((batch + 3,), -77, dtype=torch.int32)
    compact_counts = torch.full((groups + 2,), -77, dtype=torch.int32)

    def launch(plan, compact):
        prepare_commit_plan(
            counts,
            indices,
            starts,
            *plan[:6].unbind(),
            spec_query_len=8,
            null_block_id=0,
            request_indices=mapping,
            block_table=table if align_mode else None,
            num_computed_tokens=computed if align_mode else None,
            mamba_block_size=8 if align_mode else None,
            pending_lens=pending,
            flush_lens=plan[6],
            next_pending_lens=plan[7],
            state_boundary_recovery_lens=plan[8],
            flush_threshold=7,
            flush_request_indices=compact_rows if compact else None,
            flush_request_counts=compact_counts if compact else None,
        )

    # Mixed, empty, all-accepted, then mixed again catch stale IDs/counts in
    # reused buffers, including the partial last group and invalid source rows.
    for phase in ("mixed", "empty", "full", "mixed"):
        if phase == "empty":
            counts.zero_()
        elif phase == "full":
            counts.fill_(8)
        else:
            counts.copy_(torch.arange(batch, dtype=torch.int32) % 9)
        launch(scalar_plan, False)
        launch(compact_plan, True)
        torch.testing.assert_close(compact_plan, scalar_plan, rtol=0, atol=0)
        flush_cpu = scalar_plan[6, :batch].cpu()
        rows_cpu, counts_cpu = compact_rows.cpu(), compact_counts.cpu()
        for group in range(groups):
            begin, end = group * group_size, min(batch, (group + 1) * group_size)
            expected = torch.nonzero(flush_cpu[begin:end] > 0).flatten().to(torch.int32) + begin
            assert counts_cpu[group] == expected.numel()
            torch.testing.assert_close(rows_cpu[begin : begin + expected.numel()], expected, rtol=0, atol=0)
        assert torch.all(rows_cpu[batch:] == -77)
        assert torch.all(counts_cpu[groups:] == -77)


@pytest.mark.parametrize("compact", [True, False])
def test_bad_metadata_cannot_publish_stale_records(compact):
    # Rows include invalid source and destination pages, both ends of the
    # sampler mapping, a valid active row and an offset beyond actual tokens.
    mapping = torch.tensor([0, 1, -1, 6, 4, 5], dtype=torch.int32)
    pages = torch.tensor([7, 2, 3, 4, 5, 6], dtype=torch.int32)
    table = torch.tensor([[1], [7], [3], [4], [5], [6]], dtype=torch.int32)
    plan = torch.full((9, 6), -91, dtype=torch.int32)
    indices = torch.full_like(pages, -77)
    counts = torch.full((1,), -77, dtype=torch.int32)
    prepare_commit_plan(
        torch.full_like(pages, 3),
        pages,
        torch.arange(7, dtype=torch.int32) * 4,
        *plan[:6].unbind(),
        spec_query_len=4,
        null_block_id=0,
        num_pages=7,
        num_tokens=20,
        request_indices=mapping,
        block_table=table,
        num_computed_tokens=torch.zeros_like(pages),
        mamba_block_size=16,
        pending_lens=torch.ones(7, dtype=torch.int32),
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_threshold=3,
        flush_request_indices=indices if compact else None,
        flush_request_counts=counts if compact else None,
    )
    assert not plan[:, [0, 1, 2, 3, 5]].count_nonzero()
    assert plan[:, 4].tolist() == [3, 3, 0, 5, 0, 16, 4, 0, 0]
    if compact:
        assert counts.tolist() == [1]
        assert indices.tolist() == [4, -77, -77, -77, -77, -77]


def test_missing_align_column_does_not_overwrite_last_page():
    counts = torch.tensor([2, 1, 1], dtype=torch.int32)
    indices = torch.tensor([1, 2, 3], dtype=torch.int32)
    starts = torch.tensor([0, 4, 8, 12], dtype=torch.int32)
    plan = torch.full((6, 3), -1, dtype=torch.int32)
    prepare_commit_plan(
        counts,
        indices,
        starts,
        *plan.unbind(),
        spec_query_len=4,
        null_block_id=0,
        block_table=indices[:, None],
        num_computed_tokens=torch.tensor([7, -1, 8]),
        mamba_block_size=8,
        num_pages=4,
    )
    assert not plan.count_nonzero()
