"""Run the real AISBench client against a local streaming service with no model weights."""

import argparse
import csv
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def make_tokenizer(path, gsm8k):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    if gsm8k:
        # Preserve real questions even when the generator truncates them to a short prefix.
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {char: i for i, char in enumerate(alphabet)}
        tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
    else:
        vocab = {"[UNK]": 0, **{f"word{i}": i for i in range(1, 64)}}
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(path)


@contextmanager
def mock_vllm(split, gsm8k, api_key, *, slow_after=None):
    requests = []
    lock = threading.Lock()
    active = queries = hits = 0
    cached_prefixes = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def authorized(self):
            return not api_key or self.headers.get("Authorization") == f"Bearer {api_key}"

        def do_GET(self):
            if self.path == "/v1/models" and self.server.role in ("proxy", "fused"):
                if not self.authorized():
                    return self.send_error(401)
                body = json.dumps({"data": [{"id": "qwen3.8"}]}).encode()
                content_type = "application/json"
            elif self.path == "/metrics" and self.server.role != "proxy":
                capacity = 2 if self.server.role == "prefill" else 1
                with lock:
                    running, waiting = min(active, capacity), max(active - capacity, 0)
                    lookups, matched = queries, hits
                labels = '{model_name="qwen3.8",engine="0"}'
                body = (
                    f"vllm:num_requests_running{labels} {running}\n"
                    f"vllm:num_requests_waiting{labels} {waiting}\n"
                    f"vllm:prefix_cache_queries_total{labels} {lookups}\n"
                    f"vllm:prefix_cache_hits_total{labels} {matched}\n"
                    f"vllm:external_prefix_cache_queries_total{labels} {lookups - matched}\n"
                    f"vllm:external_prefix_cache_hits_total{labels} 0\n"
                ).encode()
                content_type = "text/plain"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            nonlocal active, queries, hits
            if self.path != "/v1/chat/completions" or self.server.role not in ("proxy", "fused"):
                return self.send_error(404)
            if not self.authorized():
                return self.send_error(401)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            count = request["max_tokens"]
            prompt = 64 if gsm8k else 12
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            with lock:
                requests.append(request)
                # Only delay the first confirmation. A lower batch has a new salt.
                slow = (
                    slow_after is not None
                    and len(requests) > slow_after
                    and request["cache_salt"] == requests[slow_after]["cache_salt"]
                )
                active += 1
                if gsm8k:
                    # The mock caches the first 32 tokens of each request within its salt.
                    text = request["messages"][0]["content"]
                    salt = request.get("cache_salt")
                    if len(text) <= 32:
                        prompt = 32
                        cached_prefixes[salt] = text
                    elif salt in cached_prefixes and text.startswith(cached_prefixes[salt]):
                        hits += 32
                queries += prompt
            try:
                if slow:
                    time.sleep(1)  # Four completed requests already exceed the full 12-request TTFT budget.
                for _ in range(count):
                    time.sleep(0.12 if count == 1 else 0.04)
                    data = {"choices": [{"index": 0, "delta": {"content": "x" if gsm8k else " word1"}}]}
                    self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
                    self.wfile.flush()
                usage = {"prompt_tokens": prompt, "completion_tokens": count, "total_tokens": prompt + count}
                data = {"choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n".encode())
            except (BrokenPipeError, ConnectionResetError):
                if not slow:  # The stopped retest closes its in-flight connections.
                    raise
            finally:
                with lock:
                    active -= 1

    roles = ("proxy", "prefill", "decode") if split else ("fused",)
    ports = {}
    with ExitStack() as stack:
        for role in roles:
            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
            server.role = role
            ports[role] = server.server_port
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
        yield ports, requests


def check_gsm8k(directory, requests, fixed):
    data = directory / "data"
    full, warmup, _ = json.loads((data / "generated.json").read_text(encoding="utf-8"))
    questions = sorted(
        json.loads(line)["question"] for line in (data / full).read_text(encoding="utf-8").splitlines()
    )
    assert len(questions) == 4
    for req in requests:
        (message,) = req["messages"]
        assert message["role"] == "user" and isinstance(message["content"], str)
        assert "prompt" not in req
    texts = [req["messages"][0]["content"] for req in requests]
    if fixed:
        assert sorted(texts) == questions
        assert all(req["max_tokens"] == 1 for req in requests)
        return

    prefix = json.loads((data / warmup).read_text(encoding="utf-8"))["question"]
    assert prefix and all(question.startswith(prefix) for question in questions)
    salts = [req["cache_salt"] for req in requests]
    assert salts[0] != salts[5] and all(salts)
    for offset in (0, 5):
        assert len(set(salts[offset : offset + 5])) == 1
        assert [req["max_tokens"] for req in requests[offset : offset + 5]] == [1, 5, 5, 5, 5]
        assert texts[offset] == prefix
        assert sorted(texts[offset + 1 : offset + 5]) == questions


def check_early_stop(work, proc, requests, count, *, recover):
    assert proc.returncode == (0 if recover else 2) and "提前停止".encode() in proc.stdout
    assert b"Performance Parameters" in proc.stdout
    complete = 3 if recover else 1
    assert complete * count < len(requests) < (complete + 1) * count
    (path,) = work.rglob("summary.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    first, retry, *lower = result["rounds"]
    if recover:
        assert result["status"] == "passed"
        assert result["max_running_batch_size"] == result["client_batch_size"] == 1
        assert len(lower) == 2 and all(row["client_batch_size"] == 1 and row["passed"] for row in lower)
    else:
        assert not lower and result["status"] == "no_match" and result["max_running_batch_size"] is None
    assert first["client_batch_size"] == retry["client_batch_size"] == 2
    assert first["requests"] == retry["requests"] == count
    assert first["passed"] is True and first["running_peak"] == 1
    assert list((path.parent / first["native_report"]).glob("*.csv"))
    assert retry["early_stopped"] is True and retry["passed"] is False
    assert 0 < retry["completed_requests"] < count
    assert all(retry[key] is None for key in ("native_report", "ttft_ms", "tpot_ms", "running_peak"))
    with path.with_name("aisbench_result.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == complete
    print(f"AISBench retest stopped after {retry['completed_requests']}/{count} completed requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd-split", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick-confirm", action="store_true", help="Validate a shortened passing retest")
    modes.add_argument("--early-stop", action="store_true", help="Force a slow second round to stop early")
    modes.add_argument("--gsm8k", action="store_true", help="Search with GSM8K prefix warmup")
    modes.add_argument("--fixed", action="store_true", help="Run one-token GSM8K with API authentication")
    modes.add_argument(
        "--warmup-mode", choices=("isolated", "native"), help="Explicitly warm up one synthetic request"
    )
    args = parser.parse_args()
    split = args.pd_split
    gsm8k = args.gsm8k or args.fixed
    api_key = secrets.token_urlsafe(24) if args.fixed else ""
    os.environ.update(
        AISBENCH_API_KEY=api_key,
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        PYTHONDONTWRITEBYTECODE="1",
    )
    count = 12 if args.early_stop or args.quick_confirm else 4
    server = mock_vllm(split, gsm8k, api_key, slow_after=count if args.early_stop else None)
    with tempfile.TemporaryDirectory() as tmp, server as (ports, requests):
        port = ports["proxy" if split else "fused"]
        tokenizer = Path(tmp) / "tokenizer"
        work = Path(tmp) / "results"
        make_tokenizer(tokenizer, gsm8k)
        # fmt: off
        command = [
            sys.executable, "aisbench_test.py", "--path", str(tokenizer),
            "--host-port", str(port), "--work-dir", str(work), "--dataset_path", str(Path(tmp) / "datasets"),
            "--interval-ms", "20", "--cooldown", "0",
        ]
        if args.quick_confirm:
            command += ["--quick-confirm"]
        if args.early_stop:
            # Split mode also checks that the next trial waits for cancelled requests to drain.
            command += ["--ttft-ms", "250", "--tpot-ms", "30000", "--min-batch-size", "1" if split else "2"]
        elif not args.fixed:
            command += ["--ttft-ms", "30000", "--tpot-ms", "30000"]
        if gsm8k:
            command += [
                "--concurrency", "2", "--data_num", "4", "--input_len", "64", "--output_len", "1" if args.fixed else "5",
                "--dataset_type", "normal" if args.fixed else "prefix_cache",
            ]
            if args.gsm8k:
                command += ["--prefix_test", "--repeat_rate", "0.5", "--prefix_num", "1", "--warmup_output_len", "1"]
        else:
            command += [
                "--dataset", "none", "--input_len", "12", "--output_len", "5", "--data_num", str(count),
                "--concurrency", "2", "--request_rate", "0",
            ]
            if args.warmup_mode:
                command += ["--num-warmups", "1", "--warmup-mode", args.warmup_mode]
        if split:
            command += ["--pd-split", "--prefill-port", str(ports["prefill"]), "--decode-port", str(ports["decode"])]
        # fmt: on
        proc = subprocess.run(
            command, cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if api_key:
            assert api_key.encode() not in proc.stdout
            for artifact in work.rglob("*"):
                if artifact.is_file():
                    assert api_key.encode() not in artifact.read_bytes(), artifact
        sys.stdout.buffer.write(proc.stdout)
        if args.early_stop:
            check_early_stop(work, proc, requests, count, recover=split)
            return
        proc.check_returncode()
        assert b"Performance Parameters" in proc.stdout
        assert b"\x1b" not in proc.stdout and b"\r" not in proc.stdout
        (path,) = work.rglob("summary.json")
        second_count = count // 2 if args.quick_confirm else count
        if args.quick_confirm:
            assert "快速复测 6/12".encode() in proc.stdout
        assert len(requests) == (
            4 if args.fixed else 10 if args.gsm8k or args.warmup_mode else count + second_count
        )
        if not args.gsm8k and not args.warmup_mode:
            assert not list(path.parent.glob("bs_*/warmup"))
        for req in requests:
            assert req["model"] == "qwen3.8" and req["stream"] is True and req["ignore_eos"] is True
        if gsm8k:
            check_gsm8k(path.parent, requests, args.fixed)
        elif args.warmup_mode == "native":
            assert all("cache_salt" not in req for req in requests)
        elif args.warmup_mode == "isolated":
            # Each of two rounds has a separate warmup followed by four formal requests.
            salts = [req["cache_salt"] for req in requests]
            assert all(salts) and len(set(salts)) == 4
            assert len(set(salts[1:5])) == len(set(salts[6:])) == 1
        else:
            salts = [req["cache_salt"] for req in requests]
            assert len(set(salts[:count])) == len(set(salts[count:])) == 1 and salts[0] != salts[count]
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["status"] == ("completed" if args.fixed else "passed")
        assert result["max_running_batch_size"] == (None if args.fixed else 1)
        if not args.fixed:
            assert result["client_batch_size"] == 2
        with path.with_name("aisbench_result.csv").open(newline="", encoding="utf-8") as file:
            legacy = list(csv.DictReader(file))
        assert len(result["rounds"]) == len(legacy) == (1 if args.fixed else 2)
        for row, record in zip(result["rounds"], legacy):
            assert row["client_batch_size"] == 2
            assert row["quick_confirm"] is (args.quick_confirm and row["attempt"] == 2)
            assert not row["early_stopped"]
            assert (
                row["requests"]
                == row["completed_requests"]
                == (count if row["attempt"] == 1 else second_count)
            )
            assert row["running_peak"] == 1 and row["ttft_ms"] > 0
            assert float(record["output_len"]) == (1 if args.fixed else 5)
            if args.fixed:
                assert row["passed"] is None and row["tpot_ms"] is None
                assert record["TPOT avg"] == record["TPOT SLO_P90"] == ""
            else:
                assert row["passed"] and row["tpot_ms"] > 0
            if args.gsm8k:
                role = "prefill" if split else "fused"
                assert row[f"{role}_prefix_cache_queries"] == 256
                assert row[f"{role}_prefix_cache_hits"] == 128
                assert row[f"{role}_prefix_cache_hit_rate"] == 0.5
                trial = path.parent / f"bs_2_run_{row['attempt']}"
                for stage, hits in (("warmup", 0), ("aisbench", 128)):
                    counters = json.loads((trial / stage / "cache.json").read_text(encoding="utf-8"))
                    assert counters["delta"][role]["hbm"]["hits"] == hits
            if split:
                assert row["prefill_running_peak"] == 2
                assert row["decode_running_peak"] == 1
                assert row["prefill_waiting_peak"] == 0
                assert row["decode_waiting_peak"] == 1
        print("AISBench integration passed with client concurrency 2 and observed running peak 1.")


if __name__ == "__main__":
    main()
