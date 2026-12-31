"""Authenticated equivalent of AISBench vllm_api_stream_chat, with CLI overrides."""

from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

from benchmark.auth import AuthenticatedChat

models = [
    dict(
        attr="service",
        type=AuthenticatedChat,
        abbr="vllm-api-stream-chat",
        path="",
        model="",
        stream=True,
        request_rate=0,
        use_timestamp=False,
        retry=1,
        host_ip="localhost",
        host_port=1010,
        url="",
        max_out_len=1024,
        batch_size=1,
        generation_kwargs=dict(ignore_eos=True),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
