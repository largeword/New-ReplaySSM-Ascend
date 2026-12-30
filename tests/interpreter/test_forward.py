"""Exercise the plugin forward entry with real replay kernels and stubbed Ascend ops."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from replayssm_ascend.layout import GDNReplayLayout
from tests.oracle import check_accuracy, cpu_reference, model_inputs


class AscendOps(SimpleNamespace):
    """Make uncalled Ascend-only imports available without loading torch_npu."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Mock(name=name, side_effect=AssertionError(f"Unexpected Ascend call {name}"))


def split_qkv(packed, key_dim, value_dim, key_width, value_width, *, allow_strided):
    q, k, v = packed.split((key_dim, key_dim, value_dim), dim=-1)
    return tuple(
        (x if allow_strided else x.contiguous()).view(1, len(x), -1, width)
        for x, width in ((q, key_width), (k, key_width), (v, value_width))
    )


@pytest.mark.parametrize("mode", ["direct", "strided-output", "mixed"])
def test_forward_decode(monkeypatch, record_property, mode):
    mixed = mode == "mixed"
    spec = torch.tensor([0, 2, 3, 4] if mixed else [0, 1, 2, 3])
    ordinary = torch.tensor([1])
    live = 4 + int(mixed)
    tokens = live + 3
    a_log, a, b, bias, q, k, v = model_inputs("cpu", tokens, 1, 2, 128, 128)
    packed = torch.full((tokens, 544), -7, dtype=q.dtype)[:, 16:-16]
    packed.copy_(torch.cat((q, k, v), dim=2).reshape(tokens, -1))
    output_storage = torch.full((tokens, 2, 136 if mode == "strided-output" else 128), -77, dtype=q.dtype)
    out = output_storage[:, :, :128]

    layout = GDNReplayLayout(2, 3, 128, 128, 1)
    raw = torch.zeros(3, *layout.storage_shape)
    pending, records, keys = layout.unpack(raw)
    state = torch.randn(3, 2, 128, 128) * 0.01
    before = state.clone()
    # A deferred token from the preceding round adds a known rank-one update.
    pending[1] = 1
    records[1, :, 0, :-1] = 0.125
    records[1, :, 0, -1] = 1
    keys[1, :, 0] = 0.25
    initial = before.double()
    initial[1] += 0.125 * 0.25
    if mixed:
        pending[2] = 1
        records[2, :, 0] = 1
        keys[2, :, 0] = 1

    layer = SimpleNamespace(
        prefix="layer",
        kv_cache=(None, state, raw),
        _gdn_replay_layout=layout,
        use_gdn_recoverssm=True,
        tp_size=4,
        num_spec=3,
        num_k_heads=4,
        num_v_heads=8,
        key_dim=512,
        value_dim=1024,
        head_k_dim=128,
        head_v_dim=128,
        dt_bias=bias,
        A_log=a_log,
        activation=True,
        conv1d=SimpleNamespace(bias=None),
        rearrange_mixed_qkv=lambda _: (None, None, None),
    )
    conv = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32), cache_indices=None, num_accepted_tokens=None
    )
    metadata = SimpleNamespace(
        num_actual_tokens=live,
        num_spec_decodes=1,
        num_decodes=int(mixed),
        num_decode_tokens=int(mixed),
        num_prefills=0,
        checkpoint=None,
        spec_token_indx=spec,
        non_spec_token_indx=ordinary,
        spec_state_indices_tensor=torch.tensor([[1, 0]], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
        spec_decode_metadata=SimpleNamespace(
            use_upstream_recurrent=False, use_upstream_conv=False, spec_causal_conv1d=conv
        ),
        non_spec_decode_metadata=SimpleNamespace(
            actual_seq_lengths=[1],
            causal_conv1d=SimpleNamespace(query_start_loc=torch.tensor([0, 1]), cache_indices=None),
        ),
    )
    ordinary_output = torch.full_like(v[0, :1], 9)

    def ordinary_decode(query, key, value, cache, **kwargs):
        # Pending records must have been consumed before native decode runs.
        assert pending[2].item() == 0
        torch.testing.assert_close(cache[2], before[2] + 1)
        assert torch.equal(value, v[0, ordinary])
        return ordinary_output

    gating = Mock(side_effect=lambda log, x, y, bias: (x[None], y[None]))
    ascend = AscendOps(
        GDNAttentionMetadata=SimpleNamespace,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"layer": metadata}),
        get_pcp_group=lambda: SimpleNamespace(world_size=1),
        wait_for_kv_layer_from_connector=Mock(),
        record_attention_compute_start=Mock(),
        maybe_save_kv_layer_to_connector=Mock(),
        _get_packed_conv_weights=Mock(),
        causal_conv1d_update=lambda x, *args, **kwargs: x,
        _normalize_causal_cache_indices=lambda x: x,
        _rearrange_decode_qkv=split_qkv,
        _flatten_recurrent_state_indices=lambda x, n: x.flatten()[:n],
        DeviceOperator=SimpleNamespace(fused_gdn_gating=gating),
        l2norm_fwd=lambda x: x,
        recurrent_gated_delta_rule=ordinary_decode,
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.gdn", ascend)
    forward = runpy.run_module("replayssm_ascend.attention.gdn")["_forward_core"]
    verify = Mock(wraps=forward.__globals__["gdn_recoverssm_verify"])
    monkeypatch.setitem(forward.__globals__, "gdn_recoverssm_verify", verify)
    forward(layer, packed, b[0], a, out)
    verify.assert_called_once()
    assert all(not tensor.is_contiguous() for tensor in verify.call_args.args[4:7])
    direct = verify.call_args.kwargs["out"]
    if mode == "direct":
        assert direct.data_ptr() == out.data_ptr()
    else:
        assert direct is None
    if mixed:
        assert torch.equal(out[ordinary], ordinary_output)
        assert torch.equal(gating.call_args.args[1], a[ordinary])
        assert torch.equal(gating.call_args.args[2], b[0, ordinary])
    else:
        gating.assert_not_called()

    expected, _, _ = cpu_reference(
        (a_log, a[spec], b[:, spec], bias, q[:, spec], k[:, spec], v[:, spec]), initial, [0, 4], [1]
    )
    check_accuracy(out[spec], expected[0], record_property, f"forward/{mode}")
    assert torch.equal(state[1], before[1])
    assert pending[1].item() == 1
    assert (records[1, :, 0, :-1] == 0.125).all()
    assert (output_storage[live:] == -77).all()
    assert (output_storage[:, :, 128:] == -77).all()
    ascend.maybe_save_kv_layer_to_connector.assert_called_once_with("layer", [])
