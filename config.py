"""真机直接修改本文件即可。命令行优先，其次为 --config 指定的服务配置。"""

import os
from dataclasses import dataclass, field
from pathlib import Path

# 沿用 aisbench_auto_tools_prefix 的服务配置名。URL 非空时覆盖 HOST_IP 和 HOST_PORT。
MODEL_NAME = "qwen3.8"
MODEL_PATH = "/mnt/share/weight/Qwen3.8-27B"
HOST_IP = "127.0.0.1"
HOST_PORT = 1010
URL = ""
API_KEY = os.environ.get("AISBENCH_API_KEY", "")
OUTPUT_DIR = "./artifacts"
DATASET_PATH = "./artifacts/datasets"
POD_INFO = []  # 例如 ["127.0.0.1:9510"]，分离部署时填写 Prefill 节点


@dataclass(frozen=True)
class Settings:
    # 只设 concurrency 测固定并发。填写两个毫秒上限后自动搜索，先测 concurrency 指定的上限，超限后逐次减半。
    concurrency: int | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    ttft_stat: str = "Average"
    tpot_stat: str = "Average"

    pd_split: bool = False
    host_ip: str = HOST_IP
    host_port: int = int(HOST_PORT)
    url: str = URL
    api_key: str = field(default=API_KEY, repr=False)
    pod_info: tuple[str, ...] = tuple(POD_INFO)
    prefill_host: str | None = None
    prefill_port: int = 9510
    decode_host: str | None = None
    decode_port: int = 8900
    model_name: str = MODEL_NAME
    path: Path = Path(MODEL_PATH)
    work_dir: Path = Path(OUTPUT_DIR)
    dataset_path: Path = Path(DATASET_PATH)

    # synthetic 为原生合成数据。normal 和 prefix_cache 使用 GSM8K。
    dataset_type: str = "synthetic"
    dataset: Path | None = None
    dataset_prefix: Path | None = None
    input_len: int = 8192
    output_len: int = 1024
    prefix_len: int = 0
    num_prompts: int | None = None  # 命令行参数 --data_num
    request_rate: float = 0
    repeat: int = 1
    npu_num: int = 1
    enable_think: bool = False
    prefix_test: bool = False
    prefix_num: int = 1
    repeat_rate: float = 0.0
    dp: int = 1
    warmup_output_len: int = 1
    seed: int = 1
    prefix_seed: int | None = None
    length_mean: int | None = None
    length_std: float | None = None
    length_min: int | None = None
    length_max: int | None = None
    length_mix: str = ""
    prefix_mode: str = "per_tier"
    reverse_dataset: bool = False
    reset_corpus: bool = False

    num_warmups: int = 0  # 默认直接压测，prefix_test 单独启用前缀预热
    warmup_mode: str = "isolated"
    search: str = "binary"
    min_batch_size: int = 1
    max_batch_size: int | None = None  # 未指定上限时融合 64，分离 32
    interval_ms: int = 100
    cooldown: float = 5.0
    early_stop: bool = True  # 复测中确定时延必定超限时提前结束
    quick_confirm: bool = False  # 首轮平均时延均留有至少 10% 余量时，可缩短无公共前缀的合成数据复测

    @property
    def searching(self) -> bool:
        return self.ttft_ms is not None

    def confirmation_count(self, batch: int, count: int, ttft_ms: float, tpot_ms: float) -> int:
        """按首轮结果决定复测的正式请求数，保留至少两批请求且不超过首轮总数。"""
        if (
            self.quick_confirm
            and self.ttft_ms is not None
            and self.tpot_ms is not None
            and self.dataset_type == "synthetic"
            and self.prefix_len == 0
            and self.ttft_stat == self.tpot_stat == "Average"
            and 0 <= ttft_ms <= 0.9 * self.ttft_ms
            and 0 <= tpot_ms <= 0.9 * self.tpot_ms
        ):
            return min(count, max(2 * batch, (count + 1) // 2, self.num_warmups))
        return count

    @property
    def base_url(self) -> str:
        return self.url or f"http://{self.host_ip}:{self.host_port}"
