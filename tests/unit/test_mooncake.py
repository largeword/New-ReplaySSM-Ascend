# SPDX-License-Identifier: Apache-2.0
"""Exercise upstream Mooncake registration and DMA planning with CPU pages."""

import importlib.util
import sys
from dataclasses import replace
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from replayssm_ascend.distributed import mooncake
from replayssm_ascend.integration.model import gdn_replay_layout_from_config
from replayssm_ascend.integration.release import verify_module


@pytest.fixture
def upstream(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "reference/vllm-ascend"
    prefix = "vllm_ascend.distributed.kv_transfer"
    package = prefix + ".kv_p2p.mooncake"

    def load(name):
        full_name = f"{package}.{name}"
        spec = importlib.util.spec_from_file_location(full_name, root / (full_name.replace(".", "/") + ".py"))
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full_name, mod)
        spec.loader.exec_module(mod)
        return mod

    # Load the real metadata, registration and transfer code, without an NPU
    # runtime, a live transfer engine or initialized distributed process groups.
    load("metadata")
    stubs = {
        "torch_npu": NS(),
        "vllm_ascend.ascend_config": NS(get_ascend_config=None, init_ascend_config=None),
        "vllm_ascend.core.kv_cache_placement": NS(map_kvpp_layers_to_owners=None),
        "vllm_ascend.core.kv_cache_interface": NS(AscendSFAIndexerCacheSpec=int),
        "vllm_ascend.core.kv_cache_compat": NS(SlidingWindowMLASpec=int),
        "vllm_ascend.utils": NS(get_kv_cache_tensor_layers=lambda t: t.layers),
        "vllm_ascend.models.qwen_gdn_recoverssm": NS(_uses_gdn_recoverssm=lambda cfg: cfg.cache_config.use_replayssm),
        prefix + ".utils.mooncake_transfer_engine": NS(global_te=None),
        prefix + ".utils.utils": NS(
            get_transfer_timeout_value=None,
            inject_qos=None,
            RegisterRegions=NS,
            tensor_storage_key=lambda t: t.untyped_storage().data_ptr(),
            validate_register_region_count=Mock(),
        ),
        package + ".stats": NS(MooncakeKVConnectorStats=object),
        package + ".transform": NS(create_transform=None),
        package + ".transform.executor": NS(TransformExecutor=object),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    load("utils")
    mod = load("base_worker")
    monkeypatch.setenv("_REPLAYSSM_ASCEND_LAUNCH", "1")
    monkeypatch.setenv("REPLAYSSM_VARIANT", "candidate")
    verify_module(mod)
    mooncake.install_transfer(mod)
    return mod


def descriptor(mod, depth=7, deferred=True):
    cfg = NS(
        parallel_config=NS(tensor_parallel_size=2, cp_kv_cache_interleave_size=1),
        model_config=NS(
            hf_text_config=NS(
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_value_head_dim=8,
                linear_key_head_dim=8,
            )
        ),
        speculative_config=NS(num_speculative_tokens=depth),
        cache_config=NS(use_replayssm=True),
        additional_config={},
    )
    replay = gdn_replay_layout_from_config(cfg).storage_shape if deferred else (2, depth + 1, 17)
    spec = mod.MambaSpec(
        mamba_type=mod.MambaAttentionBackendEnum.GDN_ATTN,
        block_size=128,
        shapes=((depth + 3, 32), (2, 8, 8), replay),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
    )
    return cfg, spec


def register(mod, cfg, spec, padding):
    worker = object.__new__(mod.MooncakeBaseConnectorWorker)
    worker.vllm_config = cfg
    group = NS(kv_cache_specs={"gdn": spec}, manager_cls=object, block_size=128)
    worker.kv_cache_config = NS(
        num_blocks=3,
        kv_cache_groups=[group],
        kv_cache_tensors=[NS(layers=["gdn"])],
        kv_cache_layout="HND",
    )
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.pcp_rank = worker.tp_rank = 0
    worker.pcp_size = worker.dcp_size = 1
    worker.tp_size = 2
    worker.block_size = 128
    worker.engine_id = "test"
    worker.te_rpc_port = worker.handshake_port = 0
    worker.side_channel_host = "127.0.0.1"
    worker._register_transfer_buffers = Mock()
    pages = [
        torch.zeros(3, prod(shape) + padding, dtype=dtype)[:, : prod(shape)].view(3, *shape)
        for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
    ]
    worker.register_kv_caches({"gdn": pages})
    worker._register_transfer_buffers.assert_called_once()
    for field in ("block_lens", "block_shapes", "block_strides", "kv_caches_base_addr", "layer_names"):
        setattr(worker, field, getattr(worker.transfer_metadata, field))
    worker.metadata_by_pcp_rank = {0: NS(metadata_by_tp_rank={0: worker.transfer_metadata})}
    return worker, pages


@pytest.mark.parametrize("depth,deferred", [(7, True), (3, True), (7, False)])
def test_registration_and_pull(monkeypatch, upstream, depth, deferred):
    if not deferred:
        monkeypatch.delenv("_REPLAYSSM_ASCEND_LAUNCH")
    cfg, spec = descriptor(upstream, depth, deferred)
    producer, src = register(upstream, cfg, spec, padding=8)
    consumer, dst = register(upstream, cfg, spec, padding=16)
    expected = 3 if deferred else 2
    assert producer.kv_cache_specs == consumer.kv_cache_specs
    assert len(consumer.kv_cache_specs[0].shapes) == expected
    local, remote, lengths = [], [], []
    consumer._append_mamba_transfer_addresses(
        consumer.kv_cache_specs[0], 0, 0, 2, {(0, 0): [("req", [2], [1])]}, producer, local, remote, lengths
    )
    assert local == [t[2].data_ptr() for t in dst[:expected]]
    assert remote == [t[1].data_ptr() for t in src[:expected]]
    assert lengths == [t[1].nbytes for t in src[:expected]]
    if deferred:
        layout = gdn_replay_layout_from_config(cfg)
        pending, records, keys = layout.unpack(src[2])
        pending[1] = depth - 1
        records[1].fill_(2.5)
        keys[1].fill_(3.5)
        dst[2][2].view(torch.uint8)[: lengths[2]].copy_(src[2][1].view(torch.uint8)[: lengths[2]])
        count, copied_records, copied_keys = layout.unpack(dst[2])
        assert count.tolist() == [0, 0, depth - 1]
        assert torch.equal(copied_records[2], records[1])
        assert torch.equal(copied_keys[2], keys[1])


def test_descriptor_validation_is_deferred_gdn_only(upstream):
    cfg, spec = descriptor(upstream)
    other = replace(spec, mamba_type=upstream.MambaAttentionBackendEnum.MAMBA2)
    assert upstream._persistent_mamba_transfer_spec(other, cfg) is other
    for invalid in (
        replace(spec, shapes=(*spec.shapes[:2], (8,))),
        replace(spec, dtypes=(*spec.dtypes[:2], torch.bfloat16)),
        replace(spec, shapes=spec.shapes[:2], dtypes=spec.dtypes[:2]),
    ):
        with pytest.raises(ValueError, match="packed FP32 replay"):
            upstream._persistent_mamba_transfer_spec(invalid, cfg)


def test_transfer_checks_precede_dma(upstream):
    cfg, spec = descriptor(upstream)
    producer, _ = register(upstream, cfg, spec, padding=0)
    consumer, _ = register(upstream, cfg, spec, padding=0)
    local, remote, lengths = [], [], []

    def check(error, tp=2):
        with pytest.raises(ValueError, match=error):
            consumer._append_mamba_transfer_addresses(
                spec, 0, 0, tp, {(0, 0): [("req", [2], [1])]}, producer, local, remote, lengths
            )
        assert local == remote == lengths == []

    check("TP", tp=4)
    consumer.pcp_size = 2
    check("PCP")
    consumer.pcp_size = 1
    producer.block_shapes[0][2] = (1, spec.shapes[2][0])
    check("geometry")
    producer.block_shapes[0][2] = spec.shapes[2]
    producer.block_lens[0][2] -= 4
    check("geometry")
    producer.block_lens[0][2] += 4
    consumer.block_strides[0][2] -= 4
    check("geometry")
