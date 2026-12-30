"""Collect paired steady-state HTTP measurements on an already running A3 service."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import statistics
import time
import uuid
from pathlib import Path

import requests

from replayssm_ascend.config import DEFAULT_CONFIG, DEFAULT_SPLIT_CONFIG, VARIANTS, load_config
from replayssm_ascend.serve import service_plan
from tests.e2e.smoke import DRAFTS, EXTERNAL_HITS, completion, counters, wait_ready


def measure(client, request, url, prefill_url=None, timeout=300):
    started = time.perf_counter()
    if prefill_url:
        producer = dict(request, max_tokens=1, kv_transfer_params={"do_remote_decode": True})
        _, transfer = completion(client, prefill_url, producer, timeout)
        if not transfer or not transfer.get("do_remote_prefill") or not any(transfer.get("remote_block_ids", [])):
            raise RuntimeError("Missing Mooncake pull metadata")
        request = dict(request, kv_transfer_params=transfer)
    tokens = []
    first = last = None
    with client.post(
        url + "/v1/completions", json=dict(request, stream=True), stream=True, timeout=timeout
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=None):
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("token_ids")
                if delta:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    tokens.extend(delta)
    if len(tokens) != request["max_tokens"] or first is None:
        raise RuntimeError(f"Expected {request['max_tokens']} tokens, received {len(tokens)}")
    return {
        "ttft_ms": (first - started) * 1000,
        "tpot_ms": (last - first) * 1000 / (len(tokens) - 1),
        "e2e_ms": (time.perf_counter() - started) * 1000,
        "tokens": len(tokens),
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def summarize(rows, elapsed):
    result = {"output_tokens_s": sum(r["tokens"] for r in rows) / elapsed}
    for name in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = sorted(r[name] for r in rows)
        result[name] = {
            "mean": statistics.mean(values),
            "p50": statistics.median(values),
            "p99": values[math.ceil(len(values) * 0.99) - 1],
        }
    return result


def compare(files):
    runs = [json.loads(p.read_text()) for p in files]
    by_variant = {r["variant"]: r for r in runs}
    if len(runs) != 2 or set(by_variant) != set(VARIANTS):
        raise ValueError("Supply one native result and one candidate result")
    native, candidate = by_variant["native"], by_variant["candidate"]
    if native["workload"] != candidate["workload"]:
        raise ValueError("Runs have different workloads or server settings")
    # Older native reports forced ReplaySSM off even when the input profile enabled it.
    for run in runs:
        launch = run.get("expected_launch")
        if launch is not None and (
            launch["variant"] != run["variant"] or launch["config"].get("use_replayssm") is not True
        ):
            raise ValueError("Report label or ReplaySSM setting does not match the launch plan")
    result = dict(candidate["summary"])
    result["throughput_vs_native"] = result["output_tokens_s"] / native["summary"]["output_tokens_s"]
    result["different_outputs_vs_native"] = sum(
        x["output_sha256"] != y["output_sha256"] for x, y in zip(candidate["rows"], native["rows"], strict=True)
    )
    return {"native": native["summary"], "candidate": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("NATIVE", "CANDIDATE"))
    parser.add_argument("--config", type=Path, help="override the default fused or split service profile")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--model", help="same checkpoint override used at launch")
    parser.add_argument("--mtp", type=int, choices=[3, 7])
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--pd-split", "--split", dest="split", action="store_true", help="measure prefill and decode directly"
    )
    parser.add_argument("--url")
    parser.add_argument("--prefill-url")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=8193)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(args.compare), indent=2))
        return
    if not args.variant or min(args.requests, args.concurrency, args.prompt_tokens) < 1 or args.output_tokens < 2:
        parser.error("specify --variant, positive request sizes and at least two output tokens")
    if args.prefill_url and not args.split:
        parser.error("--prefill-url requires --pd-split")
    role = "decode" if args.split else "fused"
    path = args.config or (DEFAULT_SPLIT_CONFIG if args.split else DEFAULT_CONFIG)
    overrides = dict(model=args.model, mtp=args.mtp, eager=args.eager)
    try:
        cfg = load_config(path, role=role, **overrides)
        prefill = load_config(path, role="prefill", **overrides) if args.split else None
        launch = service_plan(cfg, args.variant, role, {})
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if launch["variant"] != args.variant:
        parser.error(f"this profile resolves to {launch['variant']}, measure it with --variant {launch['variant']}")
    if args.prompt_tokens + args.output_tokens > cfg["max_model_len"]:
        parser.error("prompt and output exceed model context length")
    endpoint = args.url or f"http://127.0.0.1:{cfg['port']}"
    producer = None
    if prefill is not None:
        producer = args.prefill_url or f"http://127.0.0.1:{prefill['port']}"
    name = cfg["served_model_name"]
    seed = 419
    rng = random.Random(seed)
    requests_data = [
        dict(
            model=name,
            prompt=rng.choices(range(1000, 5000), k=args.prompt_tokens),
            max_tokens=args.output_tokens,
            temperature=0,
            return_token_ids=True,
            ignore_eos=True,
            cache_salt=uuid.uuid4().hex,
        )
        for _ in range(args.requests + args.concurrency)
    ]

    def one(body):
        with requests.Session() as client:
            return measure(client, body, endpoint, producer)

    with requests.Session() as client, concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for url in filter(None, (endpoint, producer)):
            wait_ready(client, url, name, 30)
        list(pool.map(one, requests_data[: args.concurrency]))
        before = counters(client, endpoint, name)
        start = time.perf_counter()
        rows = list(pool.map(one, requests_data[args.concurrency :]))
        elapsed = time.perf_counter() - start
        after = counters(client, endpoint, name)
        for _ in range(30):
            if after[DRAFTS] > before[DRAFTS] and (not args.split or after[EXTERNAL_HITS] > before[EXTERNAL_HITS]):
                break
            time.sleep(0.5)
            after = counters(client, endpoint, name)
        else:
            raise RuntimeError("Expected speculative decoding or split-PD counters did not advance")
    result = {
        "variant": launch["variant"],
        "workload": dict(
            config=cfg,
            role=role,
            seed=seed,
            requests=args.requests,
            concurrency=args.concurrency,
            prompt=args.prompt_tokens,
            output=args.output_tokens,
        ),
        "expected_launch": launch,
        "counter_delta": {k: after[k] - before[k] for k in before},
        "summary": summarize(rows, elapsed),
        "elapsed_seconds": elapsed,
        "rows": rows,
    }
    if prefill is not None:
        result["workload"]["prefill_config"] = prefill
    output = args.output or Path(f"artifacts/service/{args.variant}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
