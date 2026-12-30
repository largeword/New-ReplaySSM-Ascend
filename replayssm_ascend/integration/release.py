# SPDX-License-Identifier: Apache-2.0
"""Pinned vLLM-Ascend 0.34 integration surfaces (SHA-256)."""

ASCEND_COMMIT = "8c12664c734311932338b40358ce8237efa27ae3"
DIGESTS = {
    "ascend_config.py": "cf43b4faa88b44f1d168b16840e2665fbbc934a1721ab012e9a387feb3d87b88",
    "models/qwen_gdn_recoverssm.py": "e19eb2459257d89874e5110666a8cba4fb649ece48db764e90daba185236b22b",
    "patch/platform/patch_replayssm_config.py": "26050774aa5e49962ecd5f92b8337f5f104b3c928a5e8ed5637b0992f1d1181a",
    "models/qwen3_5_vl.py": "9f5ea36eb7a0d840c80f8c5800a3f384ef4680391cc5a41994365da608b57165",
    "attention/gdn_recoverssm_metadata.py": "82ae949904cbfb1b93857bdb1292c88937928e615087b772601ec61028e47fa8",
    "patch/worker/patch_qwen3_5.py": "e75c27695bc9c373059e6a3b5e10b334d9ed169fbd663668e97040388d374df0",
    "worker/v2/model_states/mamba_hybrid.py": "939dc030565b1fbcbe972a07af1a917d49f340c652695a856f75f5271fa834e0",
    "distributed/kv_transfer/kv_p2p/mooncake/base_worker.py": "ffdd637e0eb6e7273aa7d3be993e7c54794a0e867f8623f4647e6104c94612ba",
    "attention/gdn.py": "878ff53ef41722f1dfadfdb6608a8bf5e61c0c6a1cf709fb07e4ab7881fada6f",
    "ops/gdn_checkpoint.py": "9cfddad754158cc60e99949748aa9ec72b061692d7628c47c37ca62d2194a9d6",
    "attention/gdn_attn_builder.py": "65a9dc6375eaae918e56db63d0d66f760f3287d1d570bcd9ec45c29b9a37ccd2",
}
