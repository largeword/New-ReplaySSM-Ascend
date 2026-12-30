"""Exercise a running fused server or a Mooncake pull pair with greedy requests."""

import argparse
import json
import time
import uuid

import requests
from prometheus_client.parser import text_string_to_metric_families

EXTERNAL_HITS = "vllm:external_prefix_cache_hits_total"
DRAFTS = "vllm:spec_decode_num_drafts_total"


def wait_ready(client, url, model, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            client.get(url + "/health", timeout=5).raise_for_status()
            break
        except requests.RequestException as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{url} did not become healthy") from exc
            time.sleep(1)
    models = client.get(url + "/v1/models", timeout=10)
    models.raise_for_status()
    if model not in {entry["id"] for entry in models.json()["data"]}:
        raise RuntimeError(f"{url} is not serving {model!r}")


def completion(client, url, request, timeout):
    response = client.post(url + "/v1/completions", json=request, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    tokens = payload["choices"][0].get("token_ids")
    if (
        not isinstance(tokens, list)
        or len(tokens) != request["max_tokens"]
        or any(type(token) is not int or token < 0 for token in tokens)
    ):
        raise RuntimeError(f"{url} did not return {request['max_tokens']} valid token IDs")
    return tokens, payload.get("kv_transfer_params")


def counters(client, url, model):
    response = client.get(url + "/metrics", timeout=10)
    response.raise_for_status()
    values = {EXTERNAL_HITS: 0, DRAFTS: 0}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in values and sample.labels.get("model_name", model) == model:
                values[sample.name] += sample.value
    return values


def check_transfer(client, args, request):
    prefill = {**request, "max_tokens": 1, "kv_transfer_params": {"do_remote_decode": True}}
    _, transfer = completion(client, args.prefill_url, prefill, args.timeout)
    # The producer leaves the last prompt token for Decode in hybrid GDN serving.
    if (
        not isinstance(transfer, dict)
        or transfer.get("do_remote_prefill") is not True
        or not any(transfer.get("remote_block_ids") or [])
        or transfer.get("remote_num_prompt_tokens") != len(request["prompt"]) - 1
    ):
        raise RuntimeError("invalid or missing Mooncake transfer metadata")
    before = counters(client, args.url, args.model)
    decoded, _ = completion(client, args.url, {**request, "kv_transfer_params": transfer}, args.timeout)
    return decoded, wait_for_counters(client, args, before)


def wait_for_counters(client, args, before):
    # Sample before issuing any local control requests. Engine statistics can lag HTTP completion.
    deadline = time.monotonic() + 15
    while True:
        after = counters(client, args.url, args.model)
        delta = {key: after[key] - value for key, value in before.items()}
        if delta[DRAFTS] > 0 and (not args.prefill_url or delta[EXTERNAL_HITS] > 0):
            return delta
        if time.monotonic() >= deadline:
            expected = "external hits and speculative drafts" if args.prefill_url else "speculative drafts"
            raise RuntimeError(f"expected {expected} to advance, observed {delta}")
        time.sleep(0.25)


def smoke(client, args):
    wait_ready(client, args.url, args.model, args.ready_timeout)
    request = {
        "model": args.model,
        "prompt": [1000 + (i * 7) % 7000 for i in range(args.prompt_tokens)],
        "max_tokens": args.max_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "return_token_ids": True,
        "cache_salt": uuid.uuid4().hex,
    }
    result = {
        "model": args.model,
        "url": args.url,
        "prefill_url": args.prefill_url,
        "prompt_tokens": args.prompt_tokens,
    }
    if args.prefill_url:
        wait_ready(client, args.prefill_url, args.model, args.ready_timeout)
        decoded, result["decode_counter_delta"] = check_transfer(client, args, request)
        # Keep the comparison local and cold even after previous runs with this prompt.
        request = {**request, "cache_salt": uuid.uuid4().hex}
    else:
        before = counters(client, args.url, args.model)
    local, _ = completion(client, args.url, request, args.timeout)
    if not args.prefill_url:
        result["decode_counter_delta"] = wait_for_counters(client, args, before)
    if args.prefill_url and local != decoded:
        raise RuntimeError(f"split token IDs {decoded} differ from cold local generation {local}")
    repeat, _ = completion(client, args.url, request, args.timeout)
    if repeat != local:
        raise RuntimeError(f"repeat token IDs {repeat} differ from cold local generation {local}")
    return {**result, "token_ids": local, "repeat_matched": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8989", help="fused or decode server base URL")
    parser.add_argument("--prefill-url", help="prefill server base URL for a split check")
    parser.add_argument("--model", default="qwen3.8", help="served model name")
    parser.add_argument("--prompt-tokens", type=int, default=8193)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--ready-timeout", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=180, help="completion request timeout in seconds")
    args = parser.parse_args(argv)
    args.url = args.url.rstrip("/")
    if args.prefill_url:
        args.prefill_url = args.prefill_url.rstrip("/")
        if args.url == args.prefill_url:
            parser.error("prefill and decode require separate endpoints")
    if min(args.prompt_tokens, args.max_tokens) < 2 or min(args.ready_timeout, args.timeout) < 1:
        parser.error("use at least two prompt and output tokens and positive timeouts")
    with requests.Session() as client:
        result = smoke(client, args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
