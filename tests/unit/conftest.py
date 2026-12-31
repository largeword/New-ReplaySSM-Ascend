"""Keep vLLM's import-time Triton device probe on the CPU during unit tests."""

import os

os.environ["TRITON_DEFAULT_BACKEND"] = "cpu"
