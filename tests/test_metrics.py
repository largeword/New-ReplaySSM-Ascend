import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from benchmark.metrics import Sampler, cache_delta, cache_snapshot, check_model, print_cache


def gauges(running, waiting=0, *, model="qwen3.8", engine=0, hits=None):
    labels = f'engine="{engine}",model_name="{model}"'
    text = (
        f"vllm:num_requests_running{{{labels}}} {running}\n"
        f"vllm:num_requests_waiting{{{labels}}} {waiting}\n"
        f'vllm:num_requests_waiting_by_reason{{{labels},reason="capacity"}} 99\n'
    )
    if hits is not None:
        text += (
            f"vllm:prefix_cache_hits_total{{{labels}}} {hits}\n"
            f"vllm:prefix_cache_queries_total{{{labels}}} {2 * hits}\n"
        )
    return text


@contextmanager
def local_server():
    state = SimpleNamespace(text=gauges(0), status=200, requests=[], redirect=None)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests.append((self.path, self.headers.get("Authorization")))
            if state.redirect:
                self.send_response(302)
                self.send_header("Location", state.redirect)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = '{"data":[{"id":"qwen3.8"}]}'
            elif self.path == "/metrics":
                body = state.text
            else:
                self.send_error(404)
                return
            self.send_response(state.status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        state.url = f"http://127.0.0.1:{httpd.server_port}"
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield state
        finally:
            httpd.shutdown()
            thread.join()


@pytest.fixture
def server():
    with local_server() as state:
        yield state


def wait_sample(sampler, role, **values):
    deadline = time.perf_counter() + 5
    while time.perf_counter() < deadline:
        for row in sampler._rows:
            if row["role"] == role and all(row.get(k) == v for k, v in values.items()):
                return row
        time.sleep(0.005)
    pytest.fail(f"Missing {role} {values} sample. Received {sampler._rows}")


def test_model_and_idle_preflight(server, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    check_model(server.url, "qwen3.8")
    with pytest.raises(RuntimeError, match="requested model"):
        check_model(server.url, "absent")
    sampler = Sampler({"fused": server.url}, "qwen3.8", 10)
    for metrics in (gauges(1), gauges(0, 1)):
        server.text = metrics
        with pytest.raises(RuntimeError, match="busy"):
            sampler.preflight()
    server.status = 503
    with pytest.raises(RuntimeError, match="503"):
        sampler.preflight()


@pytest.mark.parametrize(
    "metrics",
    [
        gauges(0, model="another"),
        gauges(0).replace('waiting{engine="0"', 'waiting{engine="1"'),
        gauges(0) + gauges(0),
        gauges("NaN"),
        gauges("-1"),
        gauges("0.5"),
    ],
)
def test_metrics_must_be_complete(server, metrics):
    server.text = metrics
    with pytest.raises(RuntimeError, match="Cannot sample fused"):
        Sampler({"fused": server.url}, "qwen3.8", 10).preflight()


def test_fused_measurement_window_and_engine_aggregation(server, tmp_path):
    def load(a, b, waiting, hits):
        server.text = (
            gauges(a, waiting, hits=hits) + gauges(b, engine=1, hits=hits) + gauges(100, 100, model="another")
        )

    sampler = Sampler({"fused": server.url}, "qwen3.8", 10)
    load(0, 0, 0, 0)
    sampler.preflight()
    with sampler:
        load(20, 5, 0, 10)
        wait_sample(sampler, "fused", running=25)
        load(4, 0, 1, 15)
        first = wait_sample(sampler, "fused", running=4)
        load(0, 6, 2, 18)
        last = wait_sample(sampler, "fused", running=6)
        load(30, 0, 0, 19)
        wait_sample(sampler, "fused", running=30)
    path = tmp_path / "metrics.jsonl"
    sampler.save(path)
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    assert max(row["running"] for row in raw) == 30
    result = sampler.summarize(first["start"], last["end"])["fused"]
    assert result["running_peak"] == 6
    assert result["waiting_peak"] == 2
    assert 4 < result["running_mean"] < 6
    assert "prefix_cache_hits" not in result
    with pytest.raises(RuntimeError, match="No fused samples"):
        sampler.summarize(0, 1)


def test_split_independent_endpoints(server):
    with local_server() as prefill:
        urls = {"prefill": prefill.url, "decode": server.url}
        sampler = Sampler(urls, "qwen3.8", 10)
        sampler.preflight()
        server.text = gauges(3, 1)
        with sampler:
            wait_sample(sampler, "decode", running=3)
            wait_sample(sampler, "prefill", running=0)
    result = sampler.summarize(0, time.perf_counter())
    assert result["prefill"]["running_peak"] == 0
    assert result["decode"]["running_peak"] == 3
    assert "prefix_cache_hits" not in result["decode"]


def test_engine_set_changes_invalidate_measurement(server):
    sampler = Sampler({"fused": server.url}, "qwen3.8", 10)
    sampler.preflight()
    server.text = gauges(1, engine=2)
    with sampler:
        wait_sample(sampler, "fused", running=1)
    with pytest.raises(RuntimeError, match="engine set changed"):
        sampler.summarize(0, time.perf_counter())


def test_zero_and_partial_samples_are_not_capacity(server, tmp_path):
    sampler = Sampler({"fused": server.url}, "qwen3.8", 10)
    with sampler:
        idle = wait_sample(sampler, "fused", running=0)
        server.status = 503
        deadline = time.perf_counter() + 5
        while not any("error" in row for row in sampler._rows):
            assert time.perf_counter() < deadline
            time.sleep(0.005)
    with pytest.raises(RuntimeError, match="No positive fused"):
        sampler.summarize(idle["start"], idle["end"])
    with pytest.raises(RuntimeError, match="503"):
        sampler.summarize(0, time.perf_counter())
    path = tmp_path / "metrics.jsonl"
    sampler.save(path)
    assert "503" in path.read_text()
    assert not any(t.is_alive() for t in sampler._threads)


def counters(engine, hits, queries, remote=None, model="qwen3.8"):
    labels = f'model_name="{model}",engine="{engine}"'
    rows = (
        f"vllm:prefix_cache_hits_total{{{labels}}} {hits}\n"
        f"vllm:prefix_cache_queries_total{{{labels}}} {queries}\n"
    )
    if remote:
        rows += (
            f"vllm:external_prefix_cache_hits_total{{{labels}}} {remote[0]}\n"
            f"vllm:external_prefix_cache_queries_total{{{labels}}} {remote[1]}\n"
        )
    return rows


def test_prefix_phase_snapshots_and_exact_counter_increments(server, capsys):
    endpoints = {"fused": server.url}
    large = 2**54
    server.text = counters(5, large, large, (1, 4)) + counters(2, 40, 100, (0, 2))
    warmup = cache_snapshot(endpoints, "qwen3.8")
    server.text = counters(5, large + 1, large + 1, (1, 4)) + counters(2, 40, 103, (1, 4))
    server.text += counters(2, 8000, 9000, model="foreign")
    start = cache_snapshot(endpoints, "qwen3.8")
    server.text = counters(2, 90, 203, (2, 6)) + counters(5, large + 1, large + 1, (1, 4))
    end = cache_snapshot(endpoints, "qwen3.8")
    assert len(server.requests) == 3
    assert cache_delta(warmup, start)["fused"]["hbm"] == {"hits": 1, "queries": 4, "hit_rate": 0.25}
    delta = cache_delta(start, end)
    assert delta["fused"]["hbm"] == {"hits": 50, "queries": 100, "hit_rate": 0.5}
    assert delta["fused"]["external"] == {"hits": 1, "queries": 2, "hit_rate": 0.5}
    assert delta["fused"]["pods"][server.url]["engines"]["5"]["hbm"]["hit_rate"] is None
    print_cache(delta)
    output = capsys.readouterr().out
    assert "ALL_PODS" in output and "engine2" in output and "50.00% (50/100)" in output
    json.dumps(delta, allow_nan=False)


def test_multi_pod_overrides_prefill_only_and_preserves_decode(server):
    with local_server() as p1, local_server() as p2, local_server() as decode:
        endpoints = {"prefill": server.url, "decode": decode.url}
        pods = (p1.url, p2.url.removeprefix("http://"))
        p1.text = p2.text = decode.text = counters(0, 0, 0, (0, 0))
        start = cache_snapshot(endpoints, "qwen3.8", pods, "key")
        p1.text = counters(0, 1, 1)
        p2.text = counters(0, 0, 99)
        decode.text = counters(0, 0, 0, (8, 10))
        delta = cache_delta(start, cache_snapshot(endpoints, "qwen3.8", pods, "key"))
        assert delta["prefill"]["hbm"] == {"hits": 1, "queries": 100, "hit_rate": 0.01}
        assert delta["prefill"]["external"] is None
        assert delta["decode"]["external"] == {"hits": 8, "queries": 10, "hit_rate": 0.8}
        assert not server.requests
        for backend in (p1, p2, decode):
            assert backend.requests == [("/metrics", None)] * 2


@pytest.mark.parametrize(
    "after",
    [
        counters(0, 3, 8) + counters(1, 50, 100),  # A reset hidden by a positive total.
        counters(0, 5, 9),
        counters(0, 5, 9) + counters("01", 5, 9) + counters(1, 5, 9),
        counters(0, 5, 9) + counters(1, "NaN", 9),
        counters(0, 5, 9) + counters(1, 5, 8),  # Hits increased without queries.
        counters(0, 5, 9) + counters(1, 5, 9).splitlines()[0],
        gauges(0),
    ],
)
def test_cache_counters_missing_invalid_or_reset_are_unavailable(server, after):
    sources = {"fused": server.url}
    server.text = counters(0, 4, 8) + counters(1, 4, 8)
    before = cache_snapshot(sources, "qwen3.8")
    server.text = after
    delta = cache_delta(before, cache_snapshot(sources, "qwen3.8"))
    assert delta["fused"]["hbm"] is None
    assert delta["fused"]["external"] is None


def test_cache_unavailable_is_not_a_zero_or_partial_rate(server, capsys):
    with local_server() as bad:
        sources = {"fused": server.url}
        pods = (server.url, bad.url)
        bad.status = 503
        server.text = counters(0, 0, 0)
        start = cache_snapshot(sources, "qwen3.8", pods, "key")
        server.text = counters(0, 1, 5)
        delta = cache_delta(start, cache_snapshot(sources, "qwen3.8", pods, "key"))
        assert delta["fused"]["hbm"] is None
        assert delta["fused"]["pods"][server.url]["hbm"]["hit_rate"] == 0.2
        assert server.requests == bad.requests == [("/metrics", None)] * 2
        print_cache(delta)
        assert "503" in capsys.readouterr().out


def test_authorization_is_only_sent_to_configured_service(server):
    check_model(server.url, "qwen3.8", "key")
    endpoints = {"fused": server.url}
    Sampler(endpoints, "qwen3.8", 5, api_key="key").preflight()
    cache_snapshot(endpoints, "qwen3.8", api_key="key")
    assert server.requests == [
        ("/v1/models", "Bearer key"),
        ("/metrics", "Bearer key"),
        ("/metrics", "Bearer key"),
    ]
    with local_server() as other:
        server.redirect = other.url + "/v1/models"
        check_model(server.url, "qwen3.8", "key")
        assert other.requests == [("/v1/models", None)]
        server.redirect = None
        Sampler({"prefill": server.url, "decode": other.url}, "qwen3.8", 5, api_key="key").preflight()
        assert server.requests[-1] == other.requests[-1] == ("/metrics", None)


def test_disabled_cache_retains_external_measurement(server, capsys):
    config = 'vllm:cache_config_info{engine="0",enable_prefix_caching="False"} 1\n'
    endpoints = {"prefill": server.url}
    server.text = counters(0, 0, 0, (0, 0)) + config
    start = cache_snapshot(endpoints, "qwen3.8")
    server.text = config + counters(0, 0, 25, (10, 50))
    delta = cache_delta(start, cache_snapshot(endpoints, "qwen3.8"))
    assert delta["prefill"]["hbm"] is None
    assert delta["prefill"]["external"]["hit_rate"] == 0.2
    print_cache(delta)
    assert "服务已关闭前缀缓存" in capsys.readouterr().out


def test_preflight_drains_only_after_interrupted_confirmation(monkeypatch):
    from benchmark import metrics

    sampler = Sampler({"fused": "http://localhost"}, "qwen3.8", 100)
    busy = {"running": 2, "waiting": 0, "engines": ["0"]}
    snapshots = iter([busy, busy, {**busy, "running": 0}])
    delays = []
    monkeypatch.setattr(metrics, "_scrape", lambda *_: next(snapshots))
    monkeypatch.setattr(metrics.time, "sleep", delays.append)
    with pytest.raises(RuntimeError, match="busy"):
        sampler.preflight()
    assert not delays
    sampler.preflight(wait_for_idle=True)
    assert delays == [0.5]
