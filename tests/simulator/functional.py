"""A single TP rank's eager replay, using real CANN addresses and Triton launches."""

import torch

from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import (
    gather_gdn_pending_state,
    gdn_recoverssm_commit,
    materialize_gdn_pending_state,
)
from replayssm_ascend.kernels.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from replayssm_ascend.kernels.mamba.compact_conv_state import compact_conv_state
from replayssm_ascend.kernels.mamba.prepare_commit_plan import prepare_commit_plan
from replayssm_ascend.kernels.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from replayssm_ascend.layout import GDNReplayLayout
from tests.oracle import check_accuracy, cpu_reference, model_inputs


def _device(values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype).to("npu:0")


def _addresses(*tensors):
    return _device([[[t.data_ptr()], [t.stride(0)]] for t in tensors], torch.int64)


@torch.inference_mode()
def run_case(hk, hv, dim, d):
    torch.manual_seed(419)
    query = d + 1
    layout = GDNReplayLayout(hv, d, dim, dim, hk)
    # An unused page with an invalid count catches writes to the null sentinel.
    storage = torch.full((3, layout.storage_elements), float("nan"))
    storage.view(torch.int32)[:, 0] = torch.tensor([999, 0, 777], dtype=torch.int32)
    backing = storage.to("npu:0")
    pending, records, keys = layout.unpack(backing)
    initial = torch.randn(2, hv, dim, dim) * 0.02
    initial = torch.cat((initial, initial[:1]))
    state = initial.to("npu:0")
    golden = initial.double()
    descriptors = _addresses(state, records, keys)
    pending_desc = _addresses(pending)[0]
    indices, starts = _device([1]), _device([0, query])
    channels = (2 * hk + hv) * dim
    plan = torch.empty((9, 1), device="npu:0", dtype=torch.int32)
    flush_rows, flush_counts = _device([-1]), _device([-1])
    metrics = {}
    # Page 2 starts dirty. The second round crosses an alignment boundary
    # after two accepted tokens and must replace it with the final state.
    table = _device([[1, 2]])
    output_storage = torch.full((1, query + 1, hv, dim), -91, dtype=torch.bfloat16).to("npu:0")
    # Maximal next verify starts at D-1 and appends exactly D+1 candidates.
    for step, accepted in enumerate((d - 1, query)):
        inputs = model_inputs("cpu", query, hk, hv, dim, dim)
        expected, history, _ = cpu_reference(inputs, golden, [0, query], [1])
        print(f"verify {step}", flush=True)
        packed = torch.cat(inputs[4:], dim=2).to("npu:0")
        qkv = packed.split((hk, hk, hv), dim=2)
        assert all(t.stride(1) == channels for t in qkv)
        output = gdn_recoverssm_verify(
            *(x.to("npu:0") for x in inputs[:4]),
            *qkv,
            out=output_storage[:, :query],
            checkpoint_state=state,
            replay_cache=records,
            replay_keys=keys,
            query_start_loc=starts,
            state_indices=indices,
            spec_query_len=query,
            pending_lens=pending,
            replay_capacity=layout.capacity,
        )
        assert output.data_ptr() == output_storage.data_ptr()
        assert (output_storage.cpu()[:, -1] == -91).all()
        metrics[f"verify_{step}"] = check_accuracy(output, expected, None, "verify")
        golden[1] = history[0][accepted]
        print(f"plan {step}", flush=True)
        prepare_commit_plan(
            _device([accepted]),
            indices,
            starts,
            plan[0],
            None,
            None,
            plan[3],
            plan[4],
            plan[5],
            spec_query_len=query,
            null_block_id=0,
            pending_lens=pending,
            flush_lens=plan[6],
            next_pending_lens=plan[7],
            state_boundary_recovery_lens=plan[8],
            flush_threshold=d,
            flush_request_indices=flush_rows,
            flush_request_counts=flush_counts,
            num_tokens=query,
            num_pages=3,
            block_table=table,
            mamba_block_size=1024,
            num_computed_tokens=_device([1022 if step else 1022 - (d - 1)]),
        )
        kept = 0 if step else d - 1
        assert plan.cpu().flatten().tolist()[3:] == ([2, 1, 2, 2 * d, 0, d + 1] if step else [1, 0, d + 1, 0, kept, 0])
        assert flush_counts.cpu().item() == step
        if step:
            assert flush_rows.cpu().item() == 0
        print(f"commit {step}", flush=True)
        gdn_recoverssm_commit(
            state,
            records,
            descriptors,
            indices,
            plan[6],
            plan[3],
            plan[4],
            plan[8],
            spec_query_len=query,
            align_mode=True,
            replay_capacity=layout.capacity,
            replay_keys=keys,
            flush_request_indices=flush_rows,
            flush_request_counts=flush_counts,
        )
        if step:
            metrics["checkpoint"] = check_accuracy(state.cpu()[2], golden[1], None, "checkpoint")
            metrics["boundary"] = check_accuracy(state.cpu()[1], history[0][2], None, "boundary")
        else:
            assert torch.equal(state.cpu(), initial)
        print(f"convolution {step}", flush=True)
        conv_cpu = torch.randn(2, d + 3, channels, dtype=torch.bfloat16)
        conv_cpu = torch.cat((conv_cpu, conv_cpu[:1]))
        conv = conv_cpu.to("npu:0").transpose(1, 2)
        conv_desc = _device([[conv.data_ptr()], *[[stride] for stride in conv.stride()]], torch.int64)
        compact_conv_state(
            conv,
            *conv_desc.unbind(),
            indices,
            plan[0],
            plan[3],
            plan[4],
            plan[5],
            conv_history_len=3,
            align_mode=True,
            dim_stride=1,
            null_block_id=0,
            pending_base_addrs=pending_desc[0],
            pending_block_strides=pending_desc[1],
            next_pending_lens=plan[7],
        )
        final_conv = conv.transpose(1, 2).cpu()
        assert torch.equal(final_conv[1 + step, :3], conv_cpu[1, accepted - 1 : accepted + 2])
        if step:
            assert torch.equal(final_conv[1, :3], conv_cpu[1, 1:4])
        assert backing.cpu().view(torch.int32)[:, 0].tolist() == [999, kept, 0 if step else 777]
        if not step:
            print("gather", flush=True)
            gathered = gather_gdn_pending_state(
                state,
                indices,
                _device([True], torch.bool),
                replay_state=records,
                pending_lens=pending,
                spec_query_len=query,
                replay_capacity=layout.capacity,
                replay_keys=keys,
            )
            metrics["gather"] = check_accuracy(gathered.cpu()[0], golden[1], None, "gather")
            if dim == 32:
                # Use an independent destination so the second verify still has pending work.
                materialized = initial.to("npu:0")
                counters = _device([999, kept, 777, 999])
                materialize_gdn_pending_state(
                    materialized,
                    records,
                    counters[:3],
                    _device([1, 0, 3, -1]),
                    spec_query_len=query,
                    replay_capacity=layout.capacity,
                    replay_keys=keys,
                )
                metrics["materialize"] = check_accuracy(materialized.cpu()[1], golden[1], None, "materialize")
                assert torch.equal(materialized.cpu()[0], initial[0])
                assert counters.cpu().tolist() == [999, 0, 777, 999]
    assert torch.equal(state.cpu()[0], initial[0])
    return metrics


def check_boundary():
    """Cross a block below the threshold and move a second page without crossing."""
    plan = _device([[-1, -1, -1]] * 9)
    rows, counts = _device([-1] * 3), _device([-1])
    prepare_commit_plan(
        _device([3, 1, 8]),
        _device([1, 2, 0]),
        _device([0, 8, 16, 16]),
        *plan[:6].unbind(),
        spec_query_len=8,
        null_block_id=0,
        block_table=_device([[5, 6], [7, 8], [0, 0]]),
        mamba_block_size=1024,
        num_computed_tokens=_device([1022, 1, 0]),
        pending_lens=_device([999, 3, 2, 0, 0, 0, 0, 0, 0]),
        flush_lens=plan[6],
        next_pending_lens=plan[7],
        state_boundary_recovery_lens=plan[8],
        flush_request_indices=rows,
        flush_request_counts=counts,
        flush_threshold=7,
        num_tokens=16,
    )
    assert plan.cpu().T.tolist() == [
        [3, 0, 3, 6, 5, 2, 6, 0, 5],
        [1, 1, 0, 7, 0, 1023, 3, 0, 0],
        [0] * 9,
    ]
    assert counts.cpu().item() == 2
    assert rows.cpu().tolist()[:2] == [0, 1]


def check_precopy():
    """Match MRv2's byte descriptors and compare every source and destination bit."""
    from replayssm_ascend.kernels.mamba.precopy import (
        GDN_STATE_KIND_CHECKPOINT,
        GDN_STATE_KIND_NONE,
        GDN_STATE_KIND_REPLAY,
        precopy_mamba_align_fused_kernel,
    )

    layout = GDNReplayLayout(6, 7, 47, 33, 2)
    raw = torch.randint(-(2**31), 2**31 - 1, (7, layout.storage_elements + 32), dtype=torch.int32)
    pending, records, keys = layout.unpack(raw[:, 16:-16].view(torch.float32))
    counts = [0, 1, 6]
    pending[1::2] = torch.tensor(counts, dtype=torch.int32)
    expected = raw.clone()
    exp_p, exp_r, exp_k = layout.unpack(expected[:, 16:-16].view(torch.float32))
    conv = torch.randn(7, 10, 11, dtype=torch.bfloat16)
    state = torch.randn(7, 6, 47, 33)
    expected_conv, expected_state = conv.clone(), state.clone()
    for src, count in zip((1, 3, 5), counts):
        dst = src + 1
        exp_p[dst] = count
        exp_r[dst, :, :count] = records[src, :, :count]
        exp_k[dst, :, :count] = keys[src, :, :count]
        expected_state[dst] = state[src]
        expected_conv[dst, :-1] = conv[src, 1:]

    pages = raw.to("npu:0")
    views = (conv.to("npu:0"), state.to("npu:0"), pages[:, 16:-16].view(torch.float32))
    table = _device([[1, 2], [3, 4], [5, 6]])
    zeros = _device([0, 0, 0])
    ones = _device([1, 1, 1])
    kinds = _device([GDN_STATE_KIND_NONE, GDN_STATE_KIND_CHECKPOINT, GDN_STATE_KIND_REPLAY])
    geometry = (
        layout.flush_threshold,
        layout.num_value_heads,
        layout.num_key_heads,
        layout.record_width,
        layout.key_dim,
        layout.records_offset_elements,
        layout.record_head_stride_elements,
        layout.keys_offset_elements,
        layout.key_head_stride_elements,
    )
    precopy_mamba_align_fused_kernel[(4, 3, 1)](
        ones,
        zeros,
        ones,
        _device([table.data_ptr()], torch.int64),
        table.stride(0),
        _device([v.data_ptr() for v in views], torch.int64),
        _device([v.stride(0) * v.element_size() for v in views], torch.int64),
        _device([v.element_size() for v in views]),
        _device([11, state[0].numel(), layout.storage_elements], torch.int64),
        _device([10, 0, 0]),
        zeros,
        zeros,
        _device([0] * 3, torch.int64),
        _device([2, -1, 0, 1]),
        4,
        COPY_BLOCK_SIZE=1024,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=True,
        TEMPORAL_TILES=1,
        ZERO_TEMPORAL_TOKEN_BIAS=True,
        gdn_state_kind_ptr=kinds,
        GDN_REPLAY_GEOMETRY=geometry,
    )
    assert torch.equal(pages.cpu(), expected)
    assert torch.equal(views[0].cpu(), expected_conv)
    torch.testing.assert_close(views[1].cpu(), expected_state, atol=0, rtol=0)


def check_state_io():
    """Exercise real page guards including sentinel and out-of-range indices."""
    initial = torch.arange(5 * 128, dtype=torch.float32).reshape(5, 128)
    backing = initial.to("npu:0")
    state = backing[1:4]
    pages = _device([-1, 0, 1, 2, 3])
    gathered = gather_ssm_states(state, pages, _device([True, True, False, True, True], torch.bool))
    expected = torch.zeros_like(initial)
    expected[1] = initial[1]
    expected[3] = initial[3]
    assert torch.equal(gathered.cpu(), expected)
    headers = _device([9, 8, 7, 6, 5])
    scatter_ssm_states_(state, pages, (-initial).to("npu:0"), pending_lens=headers[1:4])
    initial[2:4].neg_()
    assert torch.equal(backing.cpu(), initial)
    assert headers.cpu().tolist() == [9, 8, 0, 0, 5]
