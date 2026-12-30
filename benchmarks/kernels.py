"""Compare one local GDN shard in eager decode with identical, preloaded inputs.

Run from the checkout with python -m benchmarks.kernels. CPU mode checks
numerical agreement and accounting only. The benchmark excludes sampling,
convolution projection and graph capture. Commit includes planning, checkpoint
recovery and convolution history finalization.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace


def _options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true", help="Tiny shapes under the Triton interpreter, no timing")
    parser.add_argument("--model", choices=("qwen38_27b", "qwen36_35b_a3b"), default="qwen38_27b")
    parser.add_argument("--tp", type=int, choices=(2, 4), help="NPU shard geometry, defaults to the model profile")
    parser.add_argument("--mtp", type=int, choices=(1, 3, 7), default=7)
    parser.add_argument("--trace", choices=("mixed", "short", "full"), default="mixed")
    parser.add_argument(
        "--align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the prefix-cache planner on stable pages (no forced boundary)",
    )
    parser.add_argument("--batch", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup", type=int, default=2, help="Complete untimed traces")
    parser.add_argument("--repeats", type=int, default=5, help="Complete measured traces")
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--device", type=int, default=0, help="Visible logical NPU index")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tp is None:
        args.tp = 2 if args.model == "qwen38_27b" else 4
    if args.batch is None:
        args.batch = 2 if args.cpu_check else 16
    if args.steps is None:
        args.steps = 4 if args.cpu_check else 16
    if min(args.batch, args.steps, args.repeats, args.warmup) <= 0 or args.device < 0:
        parser.error("batch, steps, repeats and warmup must be positive and device must be nonnegative")
    return args


def _acceptance(args):
    """One compulsory target step and zero to D accepted draft tokens."""
    q = args.mtp + 1
    if args.trace != "mixed":
        return [[1 if args.trace == "short" else q] * args.batch for _ in range(args.steps)]
    return [[1 + (step + 3 * row) % q for row in range(args.batch)] for step in range(args.steps)]


def _measure(run, reset, args):
    """Measure wall latency without instrumentation. Collect phase events in a second pass."""
    import torch

    for _ in range(args.warmup):
        reset()
        run()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    wall = []
    for _ in range(args.repeats):
        reset()
        torch.npu.synchronize()
        start = perf_counter()
        run()
        torch.npu.synchronize()
        wall.append((perf_counter() - start) * 1e3 / args.steps)
    peak = torch.npu.max_memory_allocated()
    events = [tuple(torch.npu.Event(enable_timing=True) for _ in range(3)) for _ in range(args.steps)]
    verify, commit = [], []
    for _ in range(args.repeats):
        reset()
        torch.npu.synchronize()
        run(events=events)
        torch.npu.synchronize()
        verify.append(sum(a.elapsed_time(b) for a, b, _ in events) / args.steps)
        commit.append(sum(b.elapsed_time(c) for _, b, c in events) / args.steps)
    return {
        "wall_ms_per_step": wall,
        "median_wall_ms_per_step": median(wall),
        "median_verify_ms_per_step": median(verify),
        "median_commit_ms_per_step": median(commit),
        "peak_npu_allocated_bytes": peak,
    }


def benchmark(args):
    import torch

    if args.cpu_check:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        name = "cpu-interpreter"
    else:
        import torch_npu  # noqa: F401
        import vllm_ascend  # noqa: F401

        torch.npu.set_device(args.device)
        device = torch.device("npu", args.device)
        name = torch.npu.get_device_name(args.device)
        if "910_93" not in name.lower():
            raise RuntimeError(f"Expected Ascend A3, found {name!r}")

    import triton
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from replayssm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
    from replayssm_ascend.kernels.gdn.gdn_recoverssm_commit import gather_gdn_pending_state, gdn_recoverssm_commit
    from replayssm_ascend.kernels.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
    from replayssm_ascend.layout import GDNReplayLayout

    class DenseCommit(GDNRecoverSSMCommitContext):
        """Keep planning identical. Replace only the compact commit grid."""

        def _commit_state(self, state_indices, *, align_mode):
            cache = self.layer_caches[0]
            plan = self.commit_plan
            gdn_recoverssm_commit(
                cache.checkpoint,
                cache.replay,
                self._state_commit_cache_address_stride_table,
                state_indices,
                plan.flush_lens,
                plan.final_state_indices,
                plan.boundary_state_indices,
                plan.state_boundary_recovery_lens,
                spec_query_len=self.spec_query_len,
                align_mode=align_mode,
                replay_capacity=cache.replay_layout.capacity,
                replay_keys=cache.replay_keys,
            )

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    batch, q = args.batch, args.mtp + 1
    hk, width = (1, 16) if args.cpu_check else (16 // args.tp, 128)
    hv = hk * (3 if args.model == "qwen38_27b" else 2)
    channels = (2 * hk + hv) * width
    layout = GDNReplayLayout(hv, args.mtp, width, width, hk)
    trace = _acceptance(args)
    counts = [torch.tensor(row, dtype=torch.int32, device=device) for row in trace]
    starts = torch.arange(batch + 1, dtype=torch.int32, device=device) * q
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    # Keep request pages stable. This isolates the scheduling cost and keeps
    # the expected number of flushes a function of acceptance alone.
    step_metadata = [{} for _ in trace]
    if args.align:
        block_size = max(1024, 1 << (args.steps * q + 1).bit_length())
        computed = torch.ones(batch, dtype=torch.int32)
        for meta, accepted in zip(step_metadata, trace):
            meta.update(
                block_table=indices[:, None], num_computed_tokens=computed.to(device), mamba_block_size=block_size
            )
            computed = computed + torch.tensor(accepted, dtype=torch.int32)
    a_log = torch.linspace(-0.4, 0.3, hv).to(device)
    bias = torch.linspace(-0.2, 0.2, hv).to(device)
    initial = (torch.randn(batch + 1, hv, width, width, generator=g) * 0.02).to(device)
    conv = torch.randn(batch + 1, args.mtp + 3, channels, dtype=torch.bfloat16, generator=g)
    if is_conv_state_dim_first():
        conv = conv.transpose(1, 2).contiguous()
    conv = conv.to(device)
    inputs = []
    for _ in trace:
        x = torch.randn(1, batch * q, channels, generator=g, dtype=torch.bfloat16).to(device)
        gates = torch.randn(2, batch * q, hv, generator=g, dtype=torch.bfloat16).to(device)
        qkv = x.split((hk * width, hk * width, hv * width), dim=-1)
        inputs.append((a_log, gates[0], gates[1], bias, *(t.unflatten(-1, (-1, width)) for t in qkv)))

    def run_kernel(mode):
        deferred = mode != "per-round"
        shape = layout.storage_shape if deferred else (hv, q, 2 * width + 1)
        replay = torch.zeros((batch + 1, *shape), device=device, dtype=torch.float32)
        layer = SimpleNamespace(
            kv_cache=(conv.clone(), initial.clone(), replay),
            num_k_heads=hk * args.tp,
            tp_size=args.tp,
            _gdn_replay_layout=layout if deferred else None,
        )
        cls = DenseCommit if mode == "candidate-dense" else GDNRecoverSSMCommitContext
        ctx = cls.create([layer], spec_query_len=q, max_num_reqs=batch)
        cache = ctx.layer_caches[0]
        output = torch.empty_like(inputs[0][-1], memory_format=torch.contiguous_format)
        outputs = []
        pending_hist = Counter()
        flush_count = 0
        expected_pending = [0] * batch

        def reset():
            cache.checkpoint.copy_(initial)
            layer.kv_cache[0].copy_(conv)
            replay.zero_()

        def run(*, events=None, check=False):
            nonlocal flush_count
            for step, tensors in enumerate(inputs):
                if events:
                    events[step][0].record()
                gdn_recoverssm_verify(
                    *tensors,
                    checkpoint_state=cache.checkpoint,
                    replay_cache=cache.replay,
                    replay_keys=cache.replay_keys,
                    pending_lens=cache.pending_lens,
                    replay_capacity=cache.replay.shape[2],
                    query_start_loc=starts,
                    state_indices=indices,
                    spec_query_len=q,
                    out=output,
                )
                if events:
                    events[step][1].record()
                ctx.commit(counts[step], indices, starts, **step_metadata[step])
                if events:
                    events[step][2].record()
                if check:
                    outputs.append(output.cpu().clone())
                    lens = ctx.commit_plan.flush_lens if deferred else ctx.commit_plan.commit_lens
                    flushed = lens.cpu().tolist()
                    pending = cache.pending_lens[1:].cpu().tolist() if deferred else [0] * batch
                    for row, accepted in enumerate(trace[step]):
                        total = expected_pending[row] + accepted
                        expected = total if not deferred or total >= args.mtp else 0
                        expected_pending[row] = total - expected
                        if flushed[row] != expected or pending[row] != expected_pending[row]:
                            raise RuntimeError(f"{mode} commit counters disagree at step {step}, row {row}")
                    flush_count += sum(n > 0 for n in flushed)
                    pending_hist.update(pending)

        # Validate and collect state counters outside all timing loops.
        run(check=True)
        final = cache.checkpoint[1:]
        if deferred:
            final = gather_gdn_pending_state(
                cache.checkpoint,
                indices,
                torch.ones(batch, dtype=torch.bool, device=device),
                replay_state=cache.replay,
                replay_keys=cache.replay_keys,
                pending_lens=cache.pending_lens,
                spec_query_len=q,
                replay_capacity=layout.capacity,
            )
        values = torch.stack(outputs), final.cpu().clone()
        del final
        if not all(t.isfinite().all() for t in values):
            raise RuntimeError(f"Non-finite results in {mode}")
        volume = hv * width * width * initial.element_size()
        metrics = {
            "flushes": flush_count,
            "flush_rate": flush_count / (args.steps * batch),
            "pending_after_commit": dict(sorted(pending_hist.items())),
            "logical_checkpoint_read_bytes": (args.steps * batch + flush_count) * volume,
            "logical_checkpoint_write_bytes": flush_count * volume,
        }
        if not args.cpu_check:
            metrics.update(_measure(run, reset, args))
        return metrics, values

    results = {}
    reference = None
    for mode in ("per-round", "candidate-compact", "candidate-dense"):
        results[mode], observed = run_kernel(mode)
        if reference is None:
            reference = observed
        else:
            torch.testing.assert_close(observed[0], reference[0], rtol=2**-6, atol=2**-6)
            torch.testing.assert_close(observed[1], reference[1], rtol=2**-10, atol=2**-16)
    return {
        "device": name,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "model": args.model,
        "tensor_parallel_size": None if args.cpu_check else args.tp,
        "local_key_heads": hk,
        "local_value_heads": hv,
        "width": width,
        "batch": batch,
        "mtp": args.mtp,
        "steps": args.steps,
        "align": args.align,
        "acceptance_profile": args.trace,
        "device_index": None if args.cpu_check else args.device,
        "trace": trace,
        "seed": args.seed,
        "total_accepted_steps": sum(map(sum, trace)),
        "warmup_traces": 0 if args.cpu_check else args.warmup,
        "measured_traces": 0 if args.cpu_check else args.repeats,
        "results": results,
    }


def main():
    args = _options()
    if args.cpu_check:
        os.environ["TRITON_INTERPRET"] = "1"
    elif (
        os.environ.get("TRITON_INTERPRET") == "1"
        or os.environ.get("CAMODEL_CONFIG_PATH")
        or "libruntime_c" in os.environ.get("LD_PRELOAD", "")
    ):
        raise SystemExit("Performance measurements require a real A3 device")
    result = json.dumps(benchmark(args), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
