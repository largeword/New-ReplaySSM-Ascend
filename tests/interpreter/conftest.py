"""Keep interpreter imports isolated from service and simulator processes."""

import os

import pytest
import torch

os.environ["TRITON_DEFAULT_BACKEND"] = "cpu"


@pytest.fixture(autouse=True)
def interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.fail("Run bash scripts/test_interpreter.sh to enable Triton before imports")
    torch.manual_seed(419)
