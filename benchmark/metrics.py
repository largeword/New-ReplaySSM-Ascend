"""Sample the vLLM scheduler independently of AISBench's client concurrency."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from http.client import HTTPException
from pathlib import Path
from statistics import fmean
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from prometheus_client.parser import text_string_to_metric_families

_HTTP = build_opener(ProxyHandler({}))
_NAMES = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
}
_PREFIXES = tuple(name + "{" for name in _NAMES)


def _get(url: str, api_key: str = "") -> str:
    request = Request(url)
    if api_key:
        if not api_key.isascii() or "\r" in api_key or "\n" in api_key:
            raise ValueError("Invalid API key")
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    try:
        with _HTTP.open(request, timeout=3) as response:
            return response.read().decode("utf-8")
    except (OSError, ValueError, HTTPException) as exc:
        raise RuntimeError(f"GET {url} failed: {exc}") from exc


def check_model(base_url: str, model: str, api_key: str = "") -> None:
    url = base_url.rstrip("/") + "/v1/models"
    try:
        response = json.loads(_get(url, api_key))
    except ValueError as exc:
        raise RuntimeError(f"Invalid model list from {url}: {exc}") from exc
    entries = response.get("data") if isinstance(response, dict) else None
    if not isinstance(entries, list) or not any(
        isinstance(item, dict) and item.get("id") == model for item in entries
    ):
        raise RuntimeError(f"{url} does not list the requested model {model!r}")


def _scrape(url: str, model: str, api_key: str = "") -> dict:
    # Skip unrelated vLLM histograms before invoking the Prometheus label parser.
    text = "\n".join(line for line in _get(url, api_key).splitlines() if line.startswith(_PREFIXES))
    values = {name: {} for name in _NAMES.values()}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.labels.get("model_name") != model:
                continue
            engine = sample.labels.get("engine", "")
            group = values[_NAMES[sample.name]]
            value = float(sample.value)
            if engine in group or not value.is_integer() or value < 0:
                raise RuntimeError(f"Duplicate or invalid {sample.name} for {model!r}, engine {engine!r}")
            group[engine] = int(value)

    engines = values["running"].keys()
    if not engines or engines != values["waiting"].keys():
        raise RuntimeError(f"Missing or mismatched running/waiting gauges for model {model!r}")
    # Sum engines within each scrape. Summing individual peaks would overstate concurrency.
    return {
        "engines": sorted(engines),
        **{name: sum(group.values()) for name, group in values.items() if group.keys() == engines},
    }


class Sampler:
    """One sampling thread per backend so slow P requests cannot delay D scrapes."""

    def __init__(self, endpoints: dict[str, str], model: str, interval_ms: int, api_key: str = ""):
        if set(endpoints) not in ({"fused"}, {"prefill", "decode"}) or interval_ms <= 0:
            raise ValueError("Expected fused or prefill/decode endpoints and a positive sampling interval")
        self.urls = {role: url.rstrip("/") + "/metrics" for role, url in endpoints.items()}
        self.model = model
        # A proxy credential does not grant access to the private P/D endpoints.
        self._key = api_key if "fused" in endpoints else ""
        self.interval = interval_ms / 1000
        self._engines = {}
        self._rows = []
        self._stop = threading.Event()
        self._threads = []

    def preflight(self, *, wait_for_idle: bool = False) -> None:
        # After an early stop the service may still be cancelling in-flight
        # requests. Only then allow a brief drain before the next trial.
        deadline = time.monotonic() + (5 if wait_for_idle else 0)
        for role, url in self.urls.items():
            while True:
                try:
                    gauges = _scrape(url, self.model, self._key)
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(f"Cannot sample {role} at {url}: {exc}") from exc
                if not gauges["running"] and not gauges["waiting"]:
                    self._engines[role] = gauges["engines"]
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"{role} is busy at {url}. Run the benchmark on an idle service")
                time.sleep(min(remaining, max(0.5, self.interval)))

    def _poll(self, role: str, url: str) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                data = _scrape(url, self.model, self._key)
            except Exception as exc:
                # Preserve the error with its time range even if AISBench is still warming up.
                data = {"error": str(exc)}
            finished = time.perf_counter()
            self._rows.append({"role": role, "start": started, "end": finished, **data})
            self._stop.wait(max(0.0, self.interval - (finished - started)))

    def __enter__(self):
        for role, url in self.urls.items():
            worker = threading.Thread(
                target=self._poll, args=(role, url), name=f"metrics-{role}", daemon=True
            )
            worker.start()
            self._threads.append(worker)
        return self

    def __exit__(self, *args):
        self._stop.set()
        for worker in self._threads:
            worker.join()

    def save(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as fp:
            for row in sorted(self._rows, key=lambda row: row["start"]):
                fp.write(json.dumps(row, allow_nan=False) + "\n")

    def summarize(self, start: float, end: float) -> dict:
        """Use only scrapes captured during the formal requests' perf_counter window."""
        result = {}
        for role, url in self.urls.items():
            rows = []
            for row in self._rows:
                if row["role"] != role or row["end"] < start or row["start"] > end:
                    continue
                if "error" in row:
                    raise RuntimeError(f"{role} sampling failed at {url}: {row['error']}")
                # Approximate collection time by the midpoint of the metrics request.
                if start <= (row["start"] + row["end"]) / 2 <= end:
                    if row["engines"] != self._engines.setdefault(role, row["engines"]):
                        raise RuntimeError(f"{role} engine set changed during measurement at {url}")
                    rows.append(row)
            if not rows:
                raise RuntimeError(
                    f"No {role} samples in the measurement window. Reduce the sampling interval"
                )
            running = [row["running"] for row in rows]
            if role != "prefill" and not any(running):
                raise RuntimeError(
                    f"No positive {role} running sample at {url}. Reduce the sampling interval"
                )
            result[role] = {
                "running_peak": max(running),
                "running_mean": fmean(running),
                "waiting_peak": max(row["waiting"] for row in rows),
                "samples": len(rows),
            }
        return result


# Counter snapshots bracket whole AISBench phases. The polling window used for
# running batches can miss prefix lookups that complete before the first poll.
_CACHE = re.compile(
    r"vllm:(external_)?prefix_cache_(hits|queries)_total\s*\{(.*)\}\s+(\S+)(?:\s+[+-]?[0-9]+)?\s*"
)
_TIERS = ("hbm", "external")


def _cache_engines(text: str, model: str) -> dict:
    engines = {}
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            # vLLM exposes this gauge per engine, often without a model_name label.
            sample = next(text_string_to_metric_families(line)).samples[0]
            labels = sample.labels
            rank = labels.get("engine", "")
            if (
                labels.get("model_name", model) == model
                and rank.isdecimal()
                and labels.get("enable_prefix_caching", "").lower() in ("false", "0")
            ):
                engines.setdefault(str(int(rank)), {})["disabled"] = True
            continue
        match = _CACHE.fullmatch(line)
        if not match:
            continue
        external, count, raw_labels, raw_value = match.groups()
        # Let Prometheus handle label escaping, but keep the original decimal
        # token count. Converting a long-lived counter to float loses increments.
        labels = next(text_string_to_metric_families(f"cache{{{raw_labels}}} 0")).samples[0].labels
        if labels.get("model_name") != model:
            continue
        rank = labels.get("engine", "")
        if not re.fullmatch("[0-9]+", rank):
            raise ValueError("Missing or invalid cache engine label")
        engine = engines.setdefault(str(int(rank)), {})
        tier = engine.setdefault("external" if external else "hbm", {})
        value = Decimal(raw_value)
        if (
            count in tier
            or not value.is_finite()
            or value < 0
            or value.adjusted() > 308
            or value != value.to_integral_value()
        ):
            raise ValueError("Duplicate or invalid cache counter")
        tier[count] = int(value)
    return engines


def _pod_url(pod: str) -> str:
    if "://" not in pod:
        if pod.count(":") > 1 and not pod.startswith("["):
            host, port = pod.rsplit(":", 1)
            pod = f"[{host}]:{port}"
        pod = "http://" + pod
    parts = urlsplit(pod)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or not parts.port
        or parts.username is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Expected a cache POD address as host:port")
    return f"{parts.scheme}://{parts.netloc}"


def cache_snapshot(
    endpoints: dict[str, str], model: str, pod_info: tuple[str, ...] = (), api_key: str = ""
) -> dict:
    """Read all four counters together, using POD_INFO for fused/prefill only."""
    sources = {role: [url.rstrip("/")] for role, url in endpoints.items()}
    if pod_info:
        sources["fused" if "fused" in endpoints else "prefill"] = list(dict.fromkeys(map(_pod_url, pod_info)))

    def fetch(url, key):
        try:
            engines = _cache_engines(_get(url + "/metrics", key), model)
            if not engines:
                return {"error": "No cache counters for the requested model"}
            return {"engines": engines}
        except (RuntimeError, InvalidOperation, ValueError, IndexError, StopIteration) as exc:
            return {"error": str(exc)}

    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = {}
        for role, urls in sources.items():
            key = api_key if role == "fused" and not pod_info else ""
            jobs[role] = {url: pool.submit(fetch, url, key) for url in urls}
        return {role: {url: job.result() for url, job in pods.items()} for role, pods in jobs.items()}


def _rate(hits, queries):
    return {"hits": hits, "queries": queries, "hit_rate": hits / queries if queries else None}


def _tier_delta(old, new):
    if old.keys() != {"hits", "queries"} or old.keys() != new.keys():
        return None
    hits = new["hits"] - old["hits"]
    queries = new["queries"] - old["queries"]
    if not 0 <= hits <= queries:
        return None
    return _rate(hits, queries)


def _aggregate(children):
    result = {}
    for tier in _TIERS:
        rows = [child.get(tier) for child in children]
        # Never turn a partial snapshot into a rate for the entire role.
        result[tier] = (
            _rate(sum(r["hits"] for r in rows), sum(r["queries"] for r in rows))
            if rows and all(rows)
            else None
        )
    return result


def cache_delta(before: dict, after: dict) -> dict:
    """Subtract per-engine first so increments cannot hide another engine's reset."""
    result = {}
    for role in dict.fromkeys([*before, *after]):
        old, new = before.get(role, {}), after.get(role, {})
        pods = {}
        for url in sorted(old.keys() | new.keys()):
            first, last = old.get(url, {}), new.get(url, {})
            left, right = first.get("engines", {}), last.get("engines", {})
            if not left or left.keys() != right.keys():
                pods[url] = {"error": first.get("error") or last.get("error") or "Cache engine set changed"}
                continue
            engines = {
                i: {tier: _tier_delta(left[i].get(tier, {}), right[i].get(tier, {})) for tier in _TIERS}
                for i in sorted(left, key=int)
            }
            for rank in engines:
                if left[rank].get("disabled") or right[rank].get("disabled"):
                    engines[rank]["disabled"] = True
                    engines[rank]["hbm"] = None
            pods[url] = {"engines": engines, **_aggregate(engines.values())}
        result[role] = {"pods": pods, **_aggregate(pods.values())}
    return result


def print_cache(delta: dict) -> None:
    def describe(counts):
        if counts is None:
            return "N/A"
        ratio = counts["hit_rate"]
        rate = "N/A" if ratio is None else f"{ratio:.2%}"
        return f"{rate} ({counts['hits']}/{counts['queries']})"

    print("Prefix cache hit summary (hits/queries)")
    for role, values in delta.items():
        for url, pod in values["pods"].items():
            if "error" in pod:
                print(f"  {role} {url} N/A ({pod['error']})")
            for engine, counters in pod.get("engines", {}).items():
                if counters.get("disabled"):
                    print(f"  {role} {url}/engine{engine} 服务已关闭前缀缓存")
                print(
                    f"  {role} {url}/engine{engine}  HBM {describe(counters['hbm'])}  "
                    f"external {describe(counters['external'])}"
                )
        print(f"  {role} ALL_PODS  HBM {describe(values['hbm'])}  external {describe(values['external'])}")
