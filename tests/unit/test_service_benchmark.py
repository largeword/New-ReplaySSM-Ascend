import json
import sys
from unittest.mock import MagicMock

import pytest

from benchmarks import service


@pytest.mark.parametrize("flag", [None, "--pd-split", "--split"])
def test_benchmark_uses_matching_servers(flag, tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    args = ["service", "--variant", "candidate", "--requests", "1", "--concurrency", "1", "--output", str(output)]
    model = "qwen3.8"
    if flag:
        args.append(flag)
    if flag == "--split":
        # An explicit profile takes precedence even when the legacy flag is used.
        profile = json.loads(service.DEFAULT_SPLIT_CONFIG.read_text())
        profile["served_model_name"] = model = "custom"
        path = tmp_path / "custom.json"
        path.write_text(json.dumps(profile))
        args.extend(["--config", str(path), "--mtp", "3"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(service, "wait_ready", MagicMock())
    counts = [{service.DRAFTS: n, service.EXTERNAL_HITS: n if flag else 0} for n in (0, 1)]
    monkeypatch.setattr(service, "counters", MagicMock(side_effect=counts))
    row = dict(tokens=128, ttft_ms=2, tpot_ms=1, e2e_ms=129, output_sha256="abc")
    measure = MagicMock(return_value=row)
    monkeypatch.setattr(service, "measure", measure)
    service.main()
    _, body, endpoint, producer = measure.call_args.args
    assert body["model"] == model
    assert endpoint == ("http://127.0.0.1:8900" if flag else "http://127.0.0.1:1010")
    assert producer == ("http://127.0.0.1:9510" if flag else None)
    result = json.loads(output.read_text())
    workload = result["workload"]
    if flag:
        assert workload["role"] == "decode"
        for role in ("config", "prefill_config"):
            assert workload[role]["speculative_config"]["num_speculative_tokens"] == (3 if flag == "--split" else 7)
            assert workload[role]["enable_prefix_caching"] is False
        assert result["counter_delta"][service.EXTERNAL_HITS] == 1
    else:
        assert workload["role"] == "fused"
        assert "prefill_config" not in workload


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


@pytest.fixture
def reports(tmp_path):
    cfg = service.load_config()
    paths = {}
    for variant, elapsed in (("native", 0.04), ("candidate", 0.02)):
        rows = [{"tokens": 8, "ttft_ms": 20, "tpot_ms": 3, "e2e_ms": 41, "output_sha256": "abc"}]
        report = dict(
            variant=variant,
            workload={"config": cfg, "requests": 1},
            expected_launch=service.service_plan(cfg, variant, "fused", {}),
            summary=service.summarize(rows, elapsed),
            rows=rows,
        )
        path = tmp_path / (variant + ".json")
        path.write_text(json.dumps(report))
        paths[variant] = path
    return paths


def test_compare_two_reports_by_label(reports, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["service", "--compare", str(reports["candidate"]), str(reports["native"])])
    service.main()
    comparison = json.loads(capsys.readouterr().out)
    assert set(comparison) == {"native", "candidate"}
    assert comparison["native"]["output_tokens_s"] == 200
    assert comparison["candidate"]["throughput_vs_native"] == 2
    assert comparison["candidate"]["different_outputs_vs_native"] == 0
    assert comparison["candidate"]["ttft_ms"]["p99"] == 20


def test_compare_detects_mismatched_workload_and_tokens(reports):
    path = reports["candidate"]
    report = json.loads(path.read_text())
    report["rows"][0]["output_sha256"] = "different"
    path.write_text(json.dumps(report))
    assert service.compare(reports.values())["candidate"]["different_outputs_vs_native"] == 1
    report["workload"]["requests"] = 2
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different workloads"):
        service.compare(reports.values())


def test_compare_requires_a_matching_native_baseline(reports):
    path = reports["native"]
    with pytest.raises(ValueError, match="one native"):
        service.compare([path, path])
    report = json.loads(path.read_text())
    report["expected_launch"]["config"]["use_replayssm"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="launch plan"):
        service.compare(reports.values())


def test_disabled_profile_cannot_be_measured_as_candidate(tmp_path, monkeypatch, capsys):
    cfg = json.loads(service.DEFAULT_CONFIG.read_text())
    cfg["use_replayssm"] = False
    path = tmp_path / "disabled.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["service", "--config", str(path), "--variant", "candidate"])
    with pytest.raises(SystemExit, match="2"):
        service.main()
    assert "measure it with --variant native" in capsys.readouterr().err
