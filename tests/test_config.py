import json
from pathlib import Path

import pytest

import aisbench_test as cli
from config import Settings

LIMITS = ["--ttft-ms", "1000", "--tpot-ms", "30"]


def test_defaults_and_manual_switches():
    fused = cli.parse_args(LIMITS)
    assert (fused.pd_split, fused.host_ip, fused.host_port, fused.model_name) == (
        False,
        "127.0.0.1",
        1010,
        "qwen3.8",
    )
    assert (fused.min_batch_size, fused.max_batch_size, fused.num_prompts) == (1, 64, None)
    assert (fused.input_len, fused.output_len, fused.prefix_len) == (8192, 1024, 0)
    assert (fused.ttft_stat, fused.tpot_stat) == ("Average", "Average")
    assert fused.early_stop and not fused.quick_confirm
    assert fused.confirmation_count(32, 120, 100, 5) == 120
    assert (fused.warmup_mode, fused.search, fused.interval_ms, fused.cooldown) == (
        "isolated",
        "binary",
        100,
        5,
    )
    split = cli.parse_args([*LIMITS, "--pd-split", "--warmup-mode", "native", "--search", "full"])
    assert (split.pd_split, split.prefill_port, split.decode_port, split.max_batch_size) == (
        True,
        9510,
        8900,
        32,
    )
    assert (split.warmup_mode, split.search) == ("native", "full")


def test_confirmation_switches_are_independent(monkeypatch):
    cfg = cli.parse_args([*LIMITS, "--quick-confirm", "--no-early-stop"])
    assert not cfg.early_stop and cfg.quick_confirm
    assert cfg.confirmation_count(32, 120, 900, 27) == 64
    monkeypatch.setattr(cli, "Settings", lambda: cfg)
    assert cli.parse_args([]) == cfg
    override = cli.parse_args(["--early-stop", "--no-quick-confirm"])
    assert override.early_stop and not override.quick_confirm
    assert override.confirmation_count(32, 120, 900, 27) == 120


@pytest.mark.parametrize(
    "batch, count, warmups, expected",
    [(32, 120, 0, 64), (8, 121, 0, 61), (32, 48, 0, 48), (8, 120, 72, 72), (8, 120, 150, 120)],
)
def test_quick_confirmation_request_count(batch, count, warmups, expected):
    cfg = cli.parse_args([*LIMITS, "--quick_confirm", "--num-warmups", str(warmups)])
    assert cfg.early_stop and cfg.confirmation_count(batch, count, 900, 27) == expected
    assert cfg.num_warmups == warmups


@pytest.mark.parametrize("ttft,tpot", [(900.01, 5), (100, 27.01), (float("nan"), 1), (0, float("inf"))])
def test_quick_confirmation_requires_margin_on_both_metrics(ttft, tpot):
    cfg = cli.parse_args([*LIMITS, "--quick-confirm"])
    assert cfg.confirmation_count(32, 120, ttft, tpot) == 120


@pytest.mark.parametrize(
    "extra",
    [
        ["--ttft-stat", "P99"],
        ["--tpot-stat", "Max"],
        ["--prefix-len", "64"],
        ["--dataset-type", "normal"],
        ["--dataset-type", "prefix_cache", "--prefix-test"],
        ["--dataset", "full.jsonl"],
    ],
)
def test_quick_confirmation_preserves_full_workload_for_other_profiles(extra):
    cfg = cli.parse_args([*LIMITS, "--quick-confirm", *extra])
    assert cfg.confirmation_count(32, 120, 100, 5) == 120


def test_quick_confirmation_requires_search():
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["--concurrency", "32", "--quick-confirm"])
    assert error.value.code == 2
    assert Settings(quick_confirm=True).confirmation_count(32, 120, 100, 5) == 120


def test_fused_profile_and_priority(tmp_path, monkeypatch):
    defaults = Settings(ttft_ms=700, tpot_ms=20, model_name="local", max_batch_size=8)
    monkeypatch.setattr(cli, "Settings", lambda: defaults)
    assert cli.parse_args([]).model_name == "local"
    path = tmp_path / "target.json"
    profile = {
        "served_model_name": "qwen3.6",
        "model": "/weights/moe",
        "host": "0.0.0.0",
        "port": 8989,
        "max_num_seqs": 16,
        "devices": [0, 1],
        "additional_config": {"replayssm_config": {"defer_flush": True}},
    }
    path.write_text(json.dumps(profile))
    assert cli.service_settings(path, None) == {
        "pd_split": False,
        "model_name": "qwen3.6",
        "path": Path("/weights/moe"),
        "host_ip": "127.0.0.1",
        "host_port": 8989,
        "max_batch_size": 16,
    }
    cfg = cli.parse_args(
        [
            "--config",
            str(path),
            "--ttft-ms",
            "800",
            "--ttft-stat",
            "p99",
            "--tpot-stat",
            "Median",
            "--host-port",
            "9000",
            "--max-batch-size",
            "24",
            "--path",
            str(tmp_path),
        ]
    )
    assert (cfg.ttft_ms, cfg.tpot_ms, cfg.ttft_stat, cfg.tpot_stat) == (800, 20, "P99", "Median")
    assert (cfg.model_name, cfg.host_port, cfg.max_batch_size, cfg.path) == ("qwen3.6", 9000, 24, tmp_path)


def test_split_profile_uses_decode_cap_and_proxy_port(tmp_path):
    path = tmp_path / "target_pd_split.json"
    profile = {
        "host": "10.1.0.1",
        "model": "/weights/dense",
        "served_model_name": "qwen3.8",
        "proxy": {"port": 8080, "script": "/server/proxy.py"},
        "mooncake": {
            "kv_connector": "MooncakeConnectorV2",
            "prefill": {"port": 8300, "max_num_seqs": 60},
            "decode": {"port": 8301, "max_num_seqs": 26, "host": "10.1.0.2"},
        },
    }
    path.write_text(json.dumps(profile))
    cfg = cli.parse_args([*LIMITS, "--config", str(path), "--prefill-port", "8302"])
    assert cfg.pd_split and (cfg.host_ip, cfg.host_port) == ("10.1.0.1", 8080)
    assert (cfg.prefill_port, cfg.decode_host, cfg.decode_port, cfg.max_batch_size) == (
        8302,
        "10.1.0.2",
        8301,
        26,
    )


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--ttft-ms", "1000"],
        [*LIMITS, "--ttft-ms", "nan"],
        [*LIMITS, "--tpot-ms", "0"],
        [*LIMITS, "--ttft-stat", "p95"],
        [*LIMITS, "--output-len", "1"],
        [*LIMITS, "--input-len", "32", "--prefix-len", "33"],
        [*LIMITS, "--host-port", "65536"],
        [*LIMITS, "--min-batch-size", "65"],
        [*LIMITS, "--num-prompts", "63"],
        [*LIMITS, "--interval-ms", "0"],
        [*LIMITS, "--cooldown", "inf"],
    ],
)
def test_reject_invalid_settings(args):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(args)
    assert error.value.code == 2


def test_reference_cli_and_search_upper_bound():
    original = (
        "--input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 "
        "--request_rate 10 --dataset_type prefix_cache --repeat_rate 50% --prefix_test --dp 2"
    ).split()
    cfg = cli.parse_args(original)
    assert cfg.dataset_type == "prefix_cache" and cfg.prefix_test
    assert cfg.num_prompts == 160 and cfg.concurrency == cfg.max_batch_size == 40
    assert cfg.request_rate == 10 and cfg.repeat_rate == 0.5 and not cfg.searching
    search = cli.parse_args([*original, "--ttft_ms", "1000", "--tpot_ms", "40", "--ttft_stat", "p90"])
    assert search.searching and search.max_batch_size == 40 and search.ttft_stat == "P90"


def test_reference_defaults_and_hyphen_aliases(tmp_path):
    cfg = cli.parse_args("--concurrency 5 --output_len 1 --test_type stream --repeat 2".split())
    assert cfg.dataset_type == "synthetic" and cfg.output_len == 1 and cfg.repeat == 2
    assert not cfg.searching
    generated = cli.parse_args(
        [*LIMITS, "--dataset-type", "normal", "--data-num", "128", "--length-mix", "4k:50,8k:50"]
    )
    assert generated.num_prompts == 128 and generated.length_mix == "4k:50,8k:50"
    source = tmp_path / "test.jsonl"
    external = cli.parse_args([*LIMITS, "--dataset", str(source), "--url", "localhost:5123/"])
    assert external.dataset_type == "normal" and external.dataset == source
    assert external.base_url == "http://localhost:5123"


@pytest.mark.parametrize(
    "args",
    [
        "--ttft_ms 10",
        "--tpot_ms 10",
        "--repeat 0",
        "--request_rate -1",
        "--npu_num 0",
        "--repeat_rate 12%",
        "--prefix_test",
        "--dataset_type prefix_cache --prefix_seed 4",
        "--dataset_type prefix_cache --repeat_rate 99% --input_len 32",
        "--dataset_type prefix_cache --repeat_rate nan",
        "--dataset_type normal --length_mean 20",
        "--dataset_type normal --length_min 30 --length_max 20",
        "--dataset_type prefix_cache --prefix_test --dataset test.jsonl",
        "--dataset_type prefix_cache --dataset_prefix test.jsonl",
        "--dataset_type normal --prefix-len 1",
        "--dataset_type normal --length_std -1 --length_mean 10",
        "--dataset_type prefix_cache --length_mix 2k:100 --repeat_rate 1",
        "--dataset_type normal --length_mix 2k:100 --dataset file",
        "--ttft-ms 5 --tpot-ms 10 --repeat 3",
        "--output_len 0",
        "--max_batch_size 2",
        "--url http://key@host:8080",
        "--dataset_type prefix_cache --prefix_num 0",
    ],
)
def test_reference_invalid_combinations(args):
    with pytest.raises(SystemExit):
        cli.parse_args(["--concurrency", "8", *args.split()])


def test_prefix_seed_and_configure_by_editing_settings(monkeypatch):
    defaults = Settings(
        concurrency=8,
        dataset_type="prefix_cache",
        repeat_rate=1,
        prefix_test=True,
        prefix_seed=42,
        url="http://example.test:81",
    )
    monkeypatch.setattr(cli, "Settings", lambda: defaults)
    assert cli.parse_args([]).prefix_seed == 42
    assert cli.parse_args(["--host_port", "1020"]).base_url == "http://127.0.0.1:1020"
    assert cli.parse_args(LIMITS).max_batch_size == 8
    assert cli.parse_args([*LIMITS, "--max_batch_size", "32"]).max_batch_size == 32


@pytest.mark.parametrize(
    "args",
    [
        ["--concurrency", "2"],
        [*LIMITS, "--dataset_type", "normal"],
        [*LIMITS, "--dataset_type", "prefix_cache", "--prefix_test", "--repeat_rate", "0.5"],
    ],
)
def test_reference_none_is_omitted_before_dataset_selection(args):
    expected = cli.parse_args(args)
    assert cli.parse_args([*args, "--dataset", "none", "--dataset_prefix", "none"]) == expected
    assert cli.parse_args([*args, "--dataset", "None", "--dataset-prefix", " NONE "]) == expected


def test_none_in_config_and_cli_override(monkeypatch):
    defaults = Settings(concurrency=2, dataset=Path("none"), dataset_prefix="none")
    monkeypatch.setattr(cli, "Settings", lambda: defaults)
    cfg = cli.parse_args([])
    assert cfg.dataset is cfg.dataset_prefix is None and cfg.dataset_type == "synthetic"
    monkeypatch.setattr(cli, "Settings", lambda: Settings(concurrency=2, dataset=Path("full.jsonl")))
    assert cli.parse_args(["--dataset", "none"]).dataset is None


def test_real_dataset_named_none_and_missing_external_prefix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for path in ("./none", str(tmp_path / "none")):
        cfg = cli.parse_args([*LIMITS, "--dataset", path, "--dataset_prefix", "none"])
        assert cfg.dataset == tmp_path / "none" and cfg.dataset_prefix is None
    with pytest.raises(SystemExit):
        cli.parse_args(
            [
                *LIMITS,
                "--dataset_type",
                "prefix_cache",
                "--prefix_test",
                "--dataset",
                "full.jsonl",
                "--dataset_prefix",
                "none",
            ]
        )
