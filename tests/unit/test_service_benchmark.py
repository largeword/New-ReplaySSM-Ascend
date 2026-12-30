import json
from unittest.mock import MagicMock

import pytest

from benchmarks import service


def test_stream_includes_producer_and_handles_multi_token_deltas(monkeypatch):
    client = MagicMock()
    clock = iter([0.0, 0.25, 0.5, 0.75])
    monkeypatch.setattr(service.time, "perf_counter", lambda: next(clock))
    producer, decoder = MagicMock(), MagicMock()
    client.post.side_effect = [producer, decoder]
    transfer = {"do_remote_prefill": True, "remote_block_ids": [[9]]}
    producer.json.return_value = {"choices": [{"token_ids": [8]}], "kv_transfer_params": transfer}
    decoder.__enter__.return_value.iter_lines.return_value = [
        b'data: {"choices":[{"token_ids":[1]}]}',
        b"",
        b'data: {"choices":[{"token_ids":[2,3]}]}',
        b"data: [DONE]",
    ]
    row = service.measure(client, {"max_tokens": 3}, "http://decode", "http://prefill")
    assert row["ttft_ms"] == 250 and row["tpot_ms"] == 125 and row["e2e_ms"] == 750
    assert client.post.call_args.kwargs["json"]["kv_transfer_params"] == transfer


def test_compare_detects_mismatched_workload(tmp_path):
    paths = []
    for variant in service.VARIANTS:
        rows = [{"tokens": 8, "ttft_ms": 20, "tpot_ms": 3, "e2e_ms": 41, "output_sha256": "abc"}]
        report = dict(variant=variant, workload={"mtp": 7}, summary=service.summarize(rows, 0.04), rows=rows)
        path = tmp_path / (variant + ".json")
        path.write_text(json.dumps(report))
        paths.append(path)
    assert service.compare(paths)["candidate"]["throughput_vs_native"] == 1
    report["rows"][0]["output_sha256"] = "different"
    paths[-1].write_text(json.dumps(report))
    assert service.compare(paths)["candidate"]["different_outputs_vs_immediate"] == 1
    report["workload"]["mtp"] = 3
    paths[-1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different workloads"):
        service.compare(paths)
