"""Supply the bearer token at request time, outside AISBench's serialized model config."""

import os

from ais_bench.benchmark.models import VLLMCustomAPIChat


class AuthenticatedChat(VLLMCustomAPIChat):
    def __init__(self, model="", **kwargs):
        kwargs["api_key"] = os.environ["AISBENCH_API_KEY"]
        super().__init__(model=model, **kwargs)
