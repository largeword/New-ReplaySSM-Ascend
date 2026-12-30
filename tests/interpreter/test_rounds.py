"""Exercise the same verify → planning → commit → convolution path as a worker."""

from types import SimpleNamespace

import pytest
import torch

from replayssm_ascend.attention import recoverssm_gdn
from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import (
    gather_gdn_pending_state,
    materialize_gdn_pending_state,
    reset_gdn_pending_state,
)
from replayssm_ascend.kernels.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from replayssm_ascend.layout import GDNReplayLayout
from tests.oracle import check_accuracy, cpu_reference, model_inputs


def ints(values):
    return torch.tensor(values, dtype=torch.int32)


def bind(monkeypatch, *, d, hk, hv, key, value, tp=4, layers=1, deferred=True, channel_first=False, max_num_reqs=8):
    """Use real CPU cache addresses. Patch only the vLLM deployment layout selector."""
    monkeypatch.setattr(recoverssm_gdn, "is_conv_state_dim_first", lambda: channel_first)
    channels = 2 * hk * key + hv * value
    layout = GDNReplayLayout(hv, d, value, key, hk) if deferred else None
    bound = []
    for _ in range(layers):
        conv = torch.randn(5, channels, d + 3, dtype=torch.bfloat16)
        if not channel_first:
            conv = conv.transpose(1, 2).contiguous()
        state = torch.randn(5, hv, value, key) * 0.02
        if deferred:
            raw = torch.full((5, layout.storage_elements + 32), -91.0)[:, 16:-16]
            pending, records, keys = layout.unpack(raw)
            pending.zero_()
            pending[0] = 999
            records.fill_(torch.nan)
            keys.fill_(torch.nan)
        else:
            raw = torch.full((5, hv, d + 1, value + key + 1), torch.nan)
        bound.append(
            SimpleNamespace(kv_cache=(conv, state, raw), num_k_heads=hk * tp, tp_size=tp, _gdn_replay_layout=layout)
        )
    return recoverssm_gdn.GDNRecoverSSMCommitContext.create(bound, spec_query_len=d + 1, max_num_reqs=max_num_reqs)


def verify(cache, inputs, starts, indices, query):
    out = torch.full_like(inputs[-1], torch.nan, memory_format=torch.contiguous_format)
    result = gdn_recoverssm_verify(
        *inputs,
        checkpoint_state=cache.checkpoint,
        replay_cache=cache.replay,
        replay_keys=cache.replay_keys,
        pending_lens=cache.pending_lens,
        replay_capacity=cache.replay.shape[2],
        query_start_loc=starts,
        state_indices=indices,
        spec_query_len=query,
        out=out,
    )
    assert result.data_ptr() == out.data_ptr()
    return out


@pytest.mark.parametrize(
    ("tp", "hv"), [(4, 8), (4, 12), (2, 24)], ids=["qwen36-moe-tp4", "qwen38-dense-tp4", "qwen38-dense-tp2"]
)
@pytest.mark.parametrize("d", [3, 7])
def test_deferred_rounds(monkeypatch, record_property, tp, hv, d):
    """Request 1 fills all 2D slots. Request 2 flushes in different rounds."""
    hk = 16 // tp
    context = bind(monkeypatch, d=d, hk=hk, hv=hv, key=128, value=128, tp=tp)
    (cache,) = context.layer_caches
    state, records, keys, pending = cache.checkpoint, cache.replay, cache.replay_keys, cache.pending_lens
    query = d + 1
    starts, indices = ints([0, query, 2 * query, 2 * query + 1, 2 * query + 1]), ints([1, 2, 0, 4])
    golden = state.double()
    counts = [0, 0]
    for step, accepted in enumerate(((1, d), (d - 2, 1), (query, d - 1))):
        inputs = model_inputs("cpu", 2 * query + 1, hk, hv, 128, 128)
        expected, histories, packed = cpu_reference(inputs, golden, starts.tolist(), indices.tolist())
        before = state.clone()
        before_headers = pending.clone()
        output = verify(cache, inputs, starts, indices, query)
        check_accuracy(output, expected, record_property, f"verify/{step}")
        assert torch.equal(state, before)
        assert torch.equal(pending, before_headers)
        for row, page in enumerate((1, 2)):
            pos = counts[row]
            span = slice(pos, pos + query)
            packed_actual = torch.cat(
                (
                    records[page, :, span, :-1],
                    keys[page, :, span].repeat_interleave(hv // hk, dim=0),
                    records[page, :, span, -1:],
                ),
                dim=-1,
            )
            check_accuracy(packed_actual, packed[page], record_property, f"records/{step}/{page}")
            golden[page] = histories[row][accepted[row]]
            # Rejected suffixes are poisoned before commit and the next verify.
            records[page, :, pos + accepted[row] :].fill_(torch.nan)
            keys[page, :, pos + accepted[row] :].fill_(torch.nan)
        cache.conv.normal_()
        conv_before = cache.conv.clone()
        context.commit(ints([*accepted, query, query]), indices, starts)
        for row, page in enumerate((1, 2)):
            total = counts[row] + accepted[row]
            counts[row] = 0 if total >= d else total
            if total >= d:
                check_accuracy(state[page], golden[page], record_property, f"commit/{step}/{page}")
            else:
                assert torch.equal(state[page], before[page])
            offset = accepted[row] - 1
            assert torch.equal(cache.conv[page, :, :3], conv_before[page, :, offset : offset + 3])
        assert pending.tolist() == [999, *counts, 0, 0]
        assert torch.equal(state[[0, 3, 4]], before[[0, 3, 4]])
        assert torch.equal(cache.conv[[0, 3, 4]], conv_before[[0, 3, 4]])


@pytest.mark.parametrize("deferred", [False, True])
def test_boundary_handoff_two_layers(monkeypatch, record_property, deferred):
    context = bind(monkeypatch, d=7, hk=2, hv=6, key=33, value=47, deferred=deferred, layers=2, channel_first=True)
    starts, pages = ints([0, 8]), ints([1])
    golden = [c.checkpoint.double() for c in context.layer_caches]
    for step, accepted in enumerate((2, 3)):
        for layer, cache in enumerate(context.layer_caches):
            inputs = model_inputs("cpu", 8, 2, 6, 33, 47)
            expected, history, _ = cpu_reference(inputs, golden[layer], [0, 8], [1])
            output = verify(cache, inputs, starts, pages, 8)
            check_accuracy(output, expected, record_property, f"verify/{step}/{layer}")
            if step == 0:
                golden[layer][1] = history[0][accepted]
            else:
                golden[layer][2] = history[0][1]
                golden[layer][3] = history[0][accepted]
            cache.conv.normal_()
        conv_before = [c.conv.clone() for c in context.layer_caches]
        context.commit(
            ints([accepted]),
            pages,
            starts,
            block_table=ints([[1, 2]] if step == 0 else [[2, 3]]),
            mamba_block_size=16,
            num_computed_tokens=ints([13 if step == 0 else 15]),
        )
        for layer, cache in enumerate(context.layer_caches):
            if step:
                check_accuracy(cache.checkpoint[2:4], golden[layer][2:4], record_property, f"boundary/{layer}")
                assert torch.equal(cache.conv[2, :, :3], conv_before[layer][1, :, :3])
                assert torch.equal(cache.conv[3, :, :3], conv_before[layer][1, :, 2:5])
            if deferred:
                assert cache.pending_lens[2:4].tolist() == [0, 0]
                if not step:
                    assert cache.pending_lens[1] == accepted


def test_prefill_gather_and_export(monkeypatch, record_property):
    context = bind(monkeypatch, d=7, hk=2, hv=6, key=33, value=47)
    (cache,) = context.layer_caches
    state, pending = cache.checkpoint, cache.pending_lens
    inputs = model_inputs("cpu", 8, 2, 6, 33, 47)
    _, history, _ = cpu_reference(inputs, state, [0, 8], [1])
    verify(cache, inputs, ints([0, 8]), ints([1]), 8)
    context.commit(ints([6]), ints([1]), ints([0, 8]))
    pending[2] = 999  # a recycled page with no initial state
    before = state.clone()
    kwargs = {"spec_query_len": 8, "replay_capacity": 14, "replay_keys": cache.replay_keys}
    result = gather_gdn_pending_state(
        state,
        ints([1, 2, 0, -1, 1]),
        torch.tensor([True, False, True, True, True]),
        replay_state=cache.replay,
        pending_lens=pending,
        **kwargs,
    )
    check_accuracy(result[0], history[0][6], record_property, "gather")
    assert torch.equal(result[0], result[4])
    assert not result[1:4].count_nonzero()
    assert torch.equal(state, before)
    assert pending.tolist() == [999, 6, 999, 0, 0]
    materialize_gdn_pending_state(
        state,
        cache.replay,
        pending,
        ints([1, 2, 0]),
        has_initial_state=torch.tensor([True, False, True]),
        **kwargs,
    )
    assert torch.equal(state[1], result[0])
    assert pending.tolist() == [999, 0, 0, 0, 0]
    pending[1:4] = 4
    reset_gdn_pending_state(pending, ints([1, 2, 3, 0]), valid_offsets=ints([1, 0, -1, 4]))
    assert pending.tolist() == [999, 0, 4, 4, 0]


@pytest.mark.parametrize("deferred", [False, True])
def test_invalid_row_window_never_promotes_stale_records(monkeypatch, deferred):
    context = bind(monkeypatch, d=3, hk=1, hv=2, key=8, value=8, deferred=deferred)
    (cache,) = context.layer_caches
    inputs = model_inputs("cpu", 5, 1, 2, 8, 8)
    starts, pages = ints([0, 5, 5]), ints([1, 0])
    cache.replay.fill_(1.0)
    original = [t.clone() for t in cache.all_pages()]
    result = verify(cache, inputs, starts, pages, 4)
    assert torch.isnan(result).all()
    context.commit(ints([1, 0]), pages, starts)
    assert not context.commit_plan.commit_lens[:2].count_nonzero()
    for tensor, expected in zip(cache.all_pages(), original):
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("bad_count", [-1, 3])
def test_bad_pending_does_not_overwrite_checkpoint(monkeypatch, bad_count):
    context = bind(monkeypatch, d=3, hk=1, hv=2, key=8, value=8)
    (cache,) = context.layer_caches
    inputs = model_inputs("cpu", 4, 1, 2, 8, 8)
    starts, pages = ints([0, 4]), ints([1])
    cache.pending_lens[1] = bad_count
    cache.replay.fill_(1.0)
    cache.replay_keys.fill_(1.0)
    original = [t.clone() for t in cache.all_pages()]
    result = verify(cache, inputs, starts, pages, 4)
    assert torch.isnan(result).all()
    context.commit(ints([1]), pages, starts)
    assert cache.pending_lens[1] == bad_count
    assert context.commit_plan.commit_lens[0] == 0
    assert context.commit_plan.flush_request_counts[0] == 0
    for tensor, expected in zip(cache.all_pages(), original):
        assert torch.equal(tensor, expected)


@pytest.mark.parametrize("gate", [0, 3], ids=["A_log", "dt_bias"])
def test_strided_gate_parameters_rejected(monkeypatch, gate):
    context = bind(monkeypatch, d=3, hk=1, hv=2, key=8, value=8)
    inputs = list(model_inputs("cpu", 4, 1, 2, 8, 8))
    inputs[gate] = inputs[gate].repeat_interleave(2)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        verify(context.layer_caches[0], inputs, ints([0, 4]), ints([1]), 4)


def test_compact_commit_across_groups_and_stale_id_reuse(monkeypatch, record_property):
    context = bind(monkeypatch, d=3, hk=1, hv=2, key=8, value=8, max_num_reqs=130)
    (cache,) = context.layer_caches
    # Only rows 5 and 129 have queries. Their records occupy distinct pages.
    indices = torch.zeros(130, dtype=torch.int32)
    indices[5], indices[129] = 1, 2
    starts = torch.zeros(131, dtype=torch.int32)
    starts[6:130], starts[130] = 4, 8
    inputs = model_inputs("cpu", 8, 1, 2, 8, 8)
    before = cache.checkpoint.clone()
    _, history, _ = cpu_reference(inputs, before, [0, 4, 8], [1, 2])
    verify(cache, inputs, starts, indices, 4)
    plan = context.commit_plan
    plan.flush_request_indices.fill_(-1)
    for active in ((1, 1), (0, 0), (0, 1), (1, 0)):
        cache.checkpoint.copy_(before)
        counts = torch.zeros_like(indices)
        counts[5], counts[129] = active[0] * 3, active[1] * 3
        context.commit(counts, indices, starts)
        assert plan.flush_request_counts[:2].tolist() == list(active)
        for row, page in enumerate((1, 2)):
            if active[row]:
                check_accuracy(cache.checkpoint[page], history[row][3], record_property, f"group/{row}/{active}")
            else:
                assert torch.equal(cache.checkpoint[page], before[page])
        assert torch.equal(cache.checkpoint[[0, 3, 4]], before[[0, 3, 4]])
