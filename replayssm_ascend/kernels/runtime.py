"""A3 launch geometry. Isolated from vLLM for interpreter and CANN tests."""

import os
from functools import lru_cache

import torch
import triton


def is_950() -> bool:
    # Only A3 is supported by this plugin. The service checks hardware on binding.
    return False


@lru_cache(maxsize=1)
def init_device_properties_triton() -> tuple[int, int]:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return 4, 192 * 1024
    props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    cores = props.get("num_vectorcore", 0)
    if cores <= 0:
        raise RuntimeError("A3 vector core count unavailable; initialize the device before capture")
    for key in ("ub_size", "max_ub_size", "unified_buffer_size", "max_shared_memory", "max_shared_mem"):
        size = props.get(key)
        if isinstance(size, (int, float)) and size >= 4096:
            return int(cores), int(size)
    return int(cores), 192 * 1024


def get_vectorcore_num() -> int:
    return init_device_properties_triton()[0]


def get_ub_size_bytes() -> int:
    return init_device_properties_triton()[1]
