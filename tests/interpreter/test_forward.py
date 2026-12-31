"""Exercise the plugin forward entry with real replay kernels and stubbed Ascend ops."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from replayssm_ascend.layout import GDNReplayLayout
from tests.oracle import check_accuracy, cpu_reference, model_inputs


def split_qkv(packed, key_dim, value_dim, key_width, value_width, *, allow_strided):
    q, k, v = packed.split((key_dim, key_dim, value_dim), dim=-1)
    return tuple(
        (x if allow_strided else x.contiguous()).view(1, len(x), -1, width)
        for x, width in ((q, key_width), (k, key_width), (v, value_width))
    )


def ascend_ops(metadata):
    """Model explicit GDN exports. A removed import should fail this test."""
    return SimpleNamespace(
        GDNAttentionMetadata=SimpleNamespace,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"layer": metadata}),
        wait_for_kv_layer_from_connector=Mock(),
        maybe_save_kv_layer_to_connector=Mock(),
        _get_packed_conv_weights=Mock(),
        causal_conv1d_update=lambda x, *args, **kwargs: x,
        causal_conv1d_update_varlen=lambda x, *args, **kwargs: x,
        _normalize_causal_cache_indices=lambda x: x,
        _rearrange_decode_qkv=split_qkv,
        _flatten_recurrent_state_indices=lambda x, n: x.flatten()[:n],
        DeviceOperator=SimpleNamespace(
            fused_gdn_gating=Mock(side_effect=lambda log, x, y, bias, **kw: (x[None], y[None]))
        ),
        l2norm_fwd=lambda x: x,
        recurrent_gated_delta_rule=None,
        PAD_SLOT_ID=-1,
        AscendGatedDeltaNetAttention=None,
        get_current_hardware_profile=lambda: SimpleNamespace(supports=lambda cap: False),
        HardwareCapability=SimpleNamespace(FLA_GDN_PREFILL=1, FLA_GDN_PREFILL_CHUNK32=2),
        _get_fla_gdn_prefill_op=None,
        _split_head_first_conv_output=lambda x, hk, hv: split_qkv(x, hk * 128, hv * 128, 128, 128, allow_strided=True),
        causal_conv1d_fn=lambda x, *args, **kwargs: x,
        chunk_gated_delta_rule=None,
        ensure_gdn_checkpoint_workspace=Mock(),
        run_gdn_checkpoint_prefill=None,
        gdn_layer_norm_scatter_npu=None,
    )


def gated(x, z):
    return (torch.nn.functional.rms_norm(x.float(), (128,), eps=1e-6) * torch.nn.functional.silu(z.float())).to(x.dtype)


def test_profile_and_inactive_graph_do_not_read_cache(monkeypatch):
    meta = SimpleNamespace(num_spec_decodes=0, num_decodes=0, num_prefills=0)
    ctx = SimpleNamespace(attn_metadata=None)
    ascend = ascend_ops(meta)
    ascend.get_forward_context = lambda: ctx
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.gdn", ascend)
    forward = runpy.run_module("replayssm_ascend.attention.gdn")["_forward_core"]
    layer = SimpleNamespace(prefix="layer", _ascend_internal_checkpoint_enabled=True)
    packed = torch.empty(2, 512)
    out = torch.full((2, 2, 128), -77.0)
    forward(layer, packed, None, None, out)
    ascend.ensure_gdn_checkpoint_workspace.assert_called_once_with(layer, packed)
    ascend.wait_for_kv_layer_from_connector.assert_not_called()
    ctx.attn_metadata = {"layer": meta}
    forward(layer, packed, None, None, out)
    ascend.wait_for_kv_layer_from_connector.assert_called_once_with("layer")
    ascend.maybe_save_kv_layer_to_connector.assert_called_once_with("layer", [])
    assert (out == -77).all()


@pytest.mark.parametrize(
    "mode", ["direct", "strided-output", "mixed", "norm", "mixed-norm", "restore", "scatter", "no-draft"]
)
def test_forward_decode(monkeypatch, record_property, mode):
    mixed = mode.startswith("mixed")
    count = 1 if mode == "no-draft" else 4
    spec = torch.tensor([0, 2, 3, 4]) if mixed else torch.arange(count)
    ordinary = torch.tensor([1])
    live = count + int(mixed)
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
        query_start_loc=torch.tensor([0, count, count], dtype=torch.int32),
        cache_indices=torch.tensor([1, 0]),
        num_accepted_tokens=torch.ones(2, dtype=torch.int32),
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
        spec_state_indices_tensor=torch.tensor([[1], [0]], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
        spec_decode_metadata=SimpleNamespace(use_upstream_conv=mode == "no-draft", spec_causal_conv1d=conv),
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

    ascend = ascend_ops(metadata)
    ascend.recurrent_gated_delta_rule = ordinary_decode
    gating = ascend.DeviceOperator.fused_gdn_gating
    z = torch.randn_like(out) if mode not in ("direct", "strided-output", "mixed") else None
    norm = Mock(side_effect=lambda x, gate, *, out: out.copy_(gated(x, gate)))
    layer.norm = SimpleNamespace(forward_oot=norm, weight=torch.ones(128), activation="swish", eps=1e-6)
    restore = torch.arange(tokens - 1, -1, -1)
    kwargs = {}

    def scatter(x, gate, weight, eps, indices, valid, *, activation, out, restore_idx):
        assert activation == "swish" and eps == 1e-6 and weight is layer.norm.weight
        if mode == "restore":
            assert indices is valid is None and torch.equal(restore_idx, restore[:live])
            out.copy_(gated(x, gate[restore_idx]))
        else:
            assert restore_idx is None and gate.shape[0] == live
            out[valid] = gated(x, gate)[indices[valid]]

    ascend.gdn_layer_norm_scatter_npu = Mock(side_effect=scatter)
    if mode == "restore":
        kwargs["restore_idx"] = restore
    if mode == "scatter":
        kwargs = dict(
            norm_scatter_idx=restore, norm_scatter_mask=restore < live, norm_scatter_out=torch.zeros_like(out)
        )
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.gdn", ascend)
    forward = runpy.run_module("replayssm_ascend.attention.gdn")["_forward_core"]
    verify = Mock(wraps=forward.__globals__["gdn_recoverssm_verify"])
    monkeypatch.setitem(forward.__globals__, "gdn_recoverssm_verify", verify)
    forward(layer, packed, b[0], a, out, z=z, **kwargs)
    verify.assert_called_once()
    if count > 1:
        assert all(not tensor.is_contiguous() for tensor in verify.call_args.args[4:7])
    direct = verify.call_args.kwargs["out"]
    if mode == "direct":
        assert direct.data_ptr() == out.data_ptr()
    else:
        assert direct is None
    if mode in ("restore", "scatter"):
        norm.assert_not_called()
        ascend.gdn_layer_norm_scatter_npu.assert_called_once()
        recurrent = ascend.gdn_layer_norm_scatter_npu.call_args.args[0]
        if mode == "restore":
            torch.testing.assert_close(out[:live], gated(recurrent, z[restore[:live]]))
        else:
            assert (out == -77).all()
            torch.testing.assert_close(kwargs["norm_scatter_out"][restore[:live]], gated(recurrent, z[:live]))
    elif z is not None:
        norm.assert_called_once()
        recurrent, gate = norm.call_args.args
        assert recurrent.data_ptr() != out.data_ptr()
        assert torch.equal(gate, z[:live])
        torch.testing.assert_close(out[:live], gated(recurrent, gate))
    else:
        norm.assert_not_called()
        recurrent = out[:live]
    if mixed:
        assert torch.equal(recurrent[ordinary], ordinary_output)
        assert torch.equal(gating.call_args.args[1], a[ordinary])
        assert torch.equal(gating.call_args.args[2], b[0, ordinary])
    else:
        gating.assert_not_called()

    expected, _, _ = cpu_reference(
        (a_log, a[spec], b[:, spec], bias, q[:, spec], k[:, spec], v[:, spec]), initial, [0, count], [1]
    )
    check_accuracy(recurrent[spec], expected[0], record_property, f"forward/{mode}")
    assert torch.equal(state[1], before[1])
    assert pending[1].item() == 1
    assert (records[1, :, 0, :-1] == 0.125).all()
    assert (output_storage[live:] == -77).all()
    assert (output_storage[:, :, 128:] == -77).all()
    ascend.wait_for_kv_layer_from_connector.assert_called_once_with("layer")
    ascend.maybe_save_kv_layer_to_connector.assert_called_once_with("layer", [])


@pytest.mark.parametrize("mode", ["triton", "fla", "checkpoint", "decode-prefill", "spec-prefill"])
def test_prefill_publishes_materialized_state(monkeypatch, mode):
    """Read a pending prefix and ignore stale records on a reused page."""
    decode = mode == "decode-prefill"
    spec = mode == "spec-prefill"
    export = mode == "checkpoint"
    raw_beta = mode in ("checkpoint", "fla")
    live = 4 + int(decode or spec)
    tokens = live + 2
    prefill_rows = torch.tensor([0, 1, 3, 4]) if spec else torch.arange(int(decode), live)
    log, a, b, bias, q, k, v = model_inputs("cpu", tokens, 1, 2, 128, 128)
    packed = torch.cat((q, k, v), dim=2).reshape(tokens, -1)
    z = torch.randn_like(v[0])
    output = torch.full_like(z, -77)

    layout = GDNReplayLayout(2, 3, 128, 128, 1)
    state = torch.randn(6, 2, 128, 128)
    before = state.clone()
    raw = torch.zeros(6, *layout.storage_shape)
    pending, records, keys = layout.unpack(raw)
    pending[1:] = 1
    records[:, :, 0] = 1
    keys[:, :, 0] = 0.25
    conv = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 3, 5] if decode else [0, 2, 4], dtype=torch.int32),
        cache_indices=torch.tensor([5, 1, 2] if decode else [1, 2]),
        initial_state_mode=torch.tensor([True, True, False] if decode else [True, False]),
    )
    checkpoint = SimpleNamespace(state_indices=torch.tensor([3, 4]), checkpoint_offsets=torch.tensor([0, 1]))
    meta = SimpleNamespace(
        num_actual_tokens=live,
        num_spec_decodes=int(spec),
        num_prefills=2,
        num_decodes=int(decode),
        num_decode_tokens=int(decode),
        non_spec_decode_metadata=SimpleNamespace(causal_conv1d=conv, actual_seq_lengths=[1]),
        non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=object()),
        non_spec_state_indices_tensor=conv.cache_indices,
        prefill_query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        prefill_state_indices=conv.cache_indices[-2:],
        prefill_has_initial_state=conv.initial_state_mode[-2:],
        checkpoint=checkpoint if export else None,
        spec_token_indx=torch.tensor([2]),
        non_spec_token_indx=prefill_rows,
        spec_state_indices_tensor=torch.tensor([[5]], dtype=torch.int32),
        spec_decode_metadata=SimpleNamespace(
            use_upstream_conv=False,
            spec_causal_conv1d=SimpleNamespace(
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                cache_indices=torch.tensor([5]),
                num_accepted_tokens=torch.tensor([1]),
            ),
        ),
    )
    norm = Mock(side_effect=lambda x, gate, *, out: out.copy_(gated(x, gate)))
    layer = SimpleNamespace(
        prefix="layer",
        kv_cache=(None, state, raw),
        _gdn_replay_layout=layout,
        tp_size=1,
        num_spec=3,
        num_k_heads=1,
        num_v_heads=2,
        key_dim=128,
        value_dim=256,
        head_k_dim=128,
        head_v_dim=128,
        dt_bias=bias,
        A_log=log,
        activation=True,
        conv1d=SimpleNamespace(bias=None),
        norm=SimpleNamespace(forward_oot=norm),
        _ascend_internal_checkpoint_enabled=export,
        _ascend_checkpoint_chunk32=export,
        _exports_checkpoints=export,
    )
    ascend = ascend_ops(meta)
    ascend.causal_conv1d_fn = Mock(wraps=ascend.causal_conv1d_fn)
    ascend.get_current_hardware_profile = lambda: SimpleNamespace(supports=lambda cap: mode == "fla")
    ascend._get_fla_gdn_prefill_op = lambda: object()
    ascend.recurrent_gated_delta_rule = Mock(return_value=v[0, :1])

    def prefill(value, initial):
        assert torch.equal(value, v[:, prefill_rows])
        assert pending[1:3].tolist() == [1, 1]
        torch.testing.assert_close(initial[0], before[1] + 0.25)
        assert torch.count_nonzero(initial[1]) == 0
        return value, initial + 3

    def triton_prefill(*, v, initial_state, **kwargs):
        result, final = prefill(v, initial_state.transpose(-1, -2))
        return result, final.transpose(-1, -2)

    def checkpoint_prefill(layer, metadata, raw_qkv, q, k, value, g, beta, initial_state):
        assert torch.equal(raw_qkv, packed[prefill_rows])
        return prefill(value, initial_state)

    ascend.chunk_gated_delta_rule = triton_prefill
    ascend.DeviceOperator.fla_gdn_prefill = lambda **kw: prefill(kw["v"], kw["initial_state"])
    ascend.run_gdn_checkpoint_prefill = checkpoint_prefill
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.gdn", ascend)
    forward = runpy.run_module("replayssm_ascend.attention.gdn")["_forward_core"]
    forward(layer, packed, b[0], a, output, z=z)
    norm.assert_called_once()
    torch.testing.assert_close(output[prefill_rows], gated(v[0, prefill_rows], z[prefill_rows]))
    assert (output[live:] == -77).all()
    assert torch.equal(ascend.causal_conv1d_fn.call_args.kwargs["query_start_loc"], meta.prefill_query_start_loc)
    gates = ascend.DeviceOperator.fused_gdn_gating.call_args
    assert torch.equal(gates.args[1], a[prefill_rows])
    assert torch.equal(gates.args[2], b[0, prefill_rows])
    assert gates.kwargs["output_raw_beta"] is raw_beta
    torch.testing.assert_close(state[1], before[1] + 3.25)
    assert (state[2] == 3).all()
    assert pending.tolist() == [0, 0, 0, 1, int(not export), int(not decode)]
    if decode:
        torch.testing.assert_close(state[5], before[5] + 0.25)
        torch.testing.assert_close(output[0], gated(v[0, 0], z[0]))
    if spec:
        assert torch.equal(state[5], before[5])
        assert torch.equal(records[5, :, 0], torch.ones_like(records[5, :, 0]))
    ascend.maybe_save_kv_layer_to_connector.assert_called_once_with("layer", [])
