import json
from unittest.mock import Mock

import pytest
import requests

from tests.e2e import smoke

DECODE = "http://127.0.0.1:8991"
PREFILL = "http://127.0.0.1:8990"
SPLIT = ["--url", DECODE, "--prefill-url", PREFILL, "--max-tokens", "3", "--prompt-tokens", "1025"]
TRANSFER = {"do_remote_prefill": True, "remote_num_prompt_tokens": 1024, "remote_block_ids": [[123], [21]]}


def completion(tokens, transfer=None):
    return Mock(**{"json.return_value": {"choices": [{"token_ids": tokens}], "kv_transfer_params": transfer}})


def metrics(hits, drafts):
    return Mock(
        text=(
            f'{smoke.EXTERNAL_HITS}{{model_name="qwen3.8",engine="0"}} {hits}\n'
            f'{smoke.DRAFTS}{{model_name="qwen3.8",engine="0"}} {drafts}\n'
            f'{smoke.DRAFTS}{{model_name="other",engine="1"}} 100\n'
        )
    )


@pytest.fixture
def client(monkeypatch):
    session = Mock()
    monkeypatch.setattr(smoke.requests, "Session", lambda: session)
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    session.get.side_effect = [
        Mock(),
        Mock(**{"json.return_value": {"data": [{"id": "qwen3.8"}]}}),
    ] * 2 + [metrics(4, 2), metrics(8, 2), metrics(8, 6)]
    session.post.side_effect = [completion([1], TRANSFER)] + [completion([11, 12, 13])] * 3
    return session


def test_split_routes_metadata_and_checks_cold_control(client, capsys):
    smoke.main(SPLIT)
    result = json.loads(capsys.readouterr().out)
    assert result["decode_counter_delta"] == {smoke.EXTERNAL_HITS: 4, smoke.DRAFTS: 4}
    assert result["token_ids"] == [11, 12, 13]
    assert result["repeat_matched"]
    assert [call.args[0] for call in client.post.call_args_list] == [
        url + "/v1/completions" for url in (PREFILL, DECODE, DECODE, DECODE)
    ]
    prefill, decode, cold, repeat = [call.kwargs["json"] for call in client.post.call_args_list]
    assert prefill["max_tokens"] == 1
    assert prefill["kv_transfer_params"] == {"do_remote_decode": True}
    assert decode["kv_transfer_params"] == TRANSFER
    assert prefill["prompt"] == decode["prompt"] == cold["prompt"]
    assert prefill["cache_salt"] == decode["cache_salt"] != cold["cache_salt"]
    assert "kv_transfer_params" not in cold
    assert repeat == cold


def test_fused_retries_readiness_and_checks_repeated_tokens(client):
    client.get.side_effect = [
        requests.ConnectionError("starting"),
        Mock(),
        Mock(**{"json.return_value": {"data": [{"id": "qwen3.6"}]}}),
        Mock(text=metrics(0, 1).text.replace("qwen3.8", "qwen3.6")),
        Mock(text=metrics(0, 3).text.replace("qwen3.8", "qwen3.6")),
    ]
    client.post.side_effect = [completion([1, 2]), completion([1, 3])]
    with pytest.raises(RuntimeError, match="repeat token IDs"):
        smoke.main(["--model", "qwen3.6", "--max-tokens", "2"])
    assert [call.args[0] for call in client.get.call_args_list] == [
        f"http://127.0.0.1:8989/{path}" for path in ("health", "health", "v1/models", "metrics", "metrics")
    ]


@pytest.mark.parametrize(
    "transfer", [None, {}, {**TRANSFER, "remote_num_prompt_tokens": 1025}, {**TRANSFER, "remote_block_ids": [[]]}]
)
def test_split_rejects_missing_or_invalid_transfer(client, transfer):
    client.post.side_effect = [completion([1], transfer)]
    with pytest.raises(RuntimeError, match="transfer metadata"):
        smoke.main(SPLIT)
    assert client.post.call_count == 1


def test_missing_drafts_fail_before_local_requests(client, monkeypatch):
    monkeypatch.setattr(smoke.time, "monotonic", Mock(side_effect=[0, 1, 2, 18]))
    with pytest.raises(RuntimeError, match="expected external hits"):
        smoke.main(SPLIT)
    assert client.post.call_count == 2


def test_split_token_divergence_fails(client):
    client.post.side_effect = [completion([1], TRANSFER), completion([11, 12, 13]), completion([11, 13, 14])]
    with pytest.raises(RuntimeError, match="split token IDs"):
        smoke.main(SPLIT)


def test_fused_requires_drafts(client, monkeypatch):
    client.get.side_effect = [
        Mock(),
        Mock(**{"json.return_value": {"data": [{"id": "qwen3.8"}]}}),
        metrics(0, 3),
        metrics(0, 3),
    ]
    client.post.side_effect = [completion([11, 12])]
    monkeypatch.setattr(smoke.time, "monotonic", Mock(side_effect=[0, 1, 18]))
    with pytest.raises(RuntimeError, match="expected speculative drafts"):
        smoke.main(["--max-tokens", "2"])


def test_truncated_completion_fails(client):
    client.get.side_effect = [
        Mock(),
        Mock(**{"json.return_value": {"data": [{"id": "qwen3.8"}]}}),
        metrics(0, 3),
    ]
    client.post.side_effect = [completion([11, 12])]
    with pytest.raises(RuntimeError, match="valid token IDs"):
        smoke.main(["--max-tokens", "3"])
