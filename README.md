# 昇腾 A3 上的 ReplaySSM

本项目为 vLLM 的 Qwen GDN 层增加按请求延迟写回状态的功能。**启动脚本在运行时直接从当前仓库加载插件**，无需安装本项目或修改 vLLM、vLLM-Ascend 源码。

| 目标 | 启动入口 |
| --- | --- |
| [本项目的延迟写回](#a3-serve) | `bash scripts/install_serve.sh`，使用默认配置 |
| [PD 分离部署](#pd-split) | `bash scripts/install_serve.sh --pd-split`，同时启动预填充、解码和代理 |
| [vLLM-Ascend 原有的 ReplaySSM](#native-serve) | `bash scripts/install_serve.sh --variant native`，默认配置保留 `--use-replayssm` |
| [原生 vLLM，关闭 ReplaySSM](#native-serve) | 将 `use_replayssm` 设为 `false` 或删除该字段，再运行 `bash scripts/install_serve.sh` |

<a id="a3-serve"></a>

## 在 A3 上启动启用 ReplaySSM 的 vLLM

以下命令均从项目根目录执行。默认在 A3 的 **0、1 号卡** 上以 TP2、DP1、MTP7 运行 Qwen3.8-27B，预填充与解码合并部署（PD 融合）。模型目录为 `/mnt/share/weight/Qwen3.8-27B`，服务地址为 `http://127.0.0.1:1010`。如果只想在 CPU 上查看启动参数，可直接跳到[本地开发与验证](#cpu-checks)。

### 1. 准备 A3 环境

真机直接使用昇腾环境自带的 Python，无需安装 uv。先加载驱动和 CANN 9.3 环境，确认 Python 3.12 已安装 torch-npu、Triton-Ascend 和 FLA。本次适配使用以下配套版本。

- vLLM-Ascend `main` 的提交 `46cf39f63`，构建目标为 `SOC_VERSION=ascend910_9391`。分离部署还需要 Mooncake。
- 同一提交的 [Dockerfile.a3](https://github.com/vllm-project/vllm-ascend/blob/46cf39f63e4bcc1174e1a92524df0f2ab5b00073/Dockerfile.a3) 默认使用 vLLM `v0.36.0`（`770a0d5ea`），通过 `VLLM_TARGET_DEVICE=empty` 构建。

**从旧环境迁移时，建议按这份 Dockerfile 配套更新两个框架。** 只更新项目仓库或核心 vLLM，无法补齐旧版 vLLM-Ascend 缺少的 GDN 接口。启动器不会下载安装依赖，也不会自动拉取上游代码。其他版本只要接口兼容，也可以启动。

确认模型目录包含 MTP 权重后，直接在仓库中执行下面的启动命令。脚本不调用 pip，不写入 Python 安装目录，也不要求配置 `PYTHONPATH`。它优先使用 `REPLAYSSM_PYTHON`，未指定时依次查找 `PATH` 中的 `python3` 和 `python`。有多个环境时，可先执行 `export REPLAYSSM_PYTHON=/path/to/ascend-env/bin/python`，指向原生 vLLM 使用的解释器。

### 2. 预览参数并启动服务

默认的融合配置在 [configs/target.json](configs/target.json)，不包含 Mooncake 和代理设置。以下两个开关共同启用按请求延迟写回。

```json
{
  "use_replayssm": true,
  "additional_config": {"replayssm_config": {"defer_flush": true}}
}
```

**`use_replayssm` 决定是否传入 `--use-replayssm`。** 只有它为 `true` 时，`defer_flush` 才生效。关闭或省略 `defer_flush` 会使用 vLLM-Ascend 自带的 ReplaySSM。详见[写回策略与对照模式](#写回策略与对照模式)。

默认配置启用 `trust_remote_code`，并将 `allowed_local_media_path` 设为 `/`。请只加载可信模型并限制客户端访问。若无需读取本地媒体，可删除该路径设置。可以先预览传给 vLLM 的参数。

```bash
bash scripts/install_serve.sh --plan
```

**`--plan` 只打印启动配置并退出。** 它不会加载权重、分配 NPU 显存或启动 HTTP 服务，也不会验证运行时是否可用。

正式启动时去掉 `--plan`，在前台运行以下命令。

```bash
bash scripts/install_serve.sh
```

如需临时更换权重目录，可追加 `--model /path/to/model`。默认情况下，[启动器](replayssm_ascend/serve.py) 设置 `ASCEND_RT_VISIBLE_DEVICES=0,1` 和 `REPLAYSSM_VARIANT=candidate`，向 vLLM 传入 `--use-replayssm`。启动器自行处理 `replayssm_config.defer_flush`，避免 MTP 创建草稿模型时将项目专用字段传入昇腾配置校验。预览时可在 `config` 里看到这个开关，`vllm_argv` 中会省略它。

融合和分离部署共用[候选模式入口](replayssm_ascend/_candidate.py)。主进程在 vLLM 初始化平台前调用 [`register()`](replayssm_ascend/plugin.py)。通过 `spawn` 启动的 EngineCore 和工作进程会在导入各自的运行目标前注册同一套 Hook。插件在加载模块时核对[实际使用的 vLLM-Ascend 接口](replayssm_ascend/integration/release.py)。注释、格式和无关配置项的变化不会阻止启动。仅分离部署检查 Mooncake 接口。

### 3. 确认服务已启动

在另一个终端检查健康状态和模型列表，再发送一次请求。请求中的模型名使用配置里的 `served_model_name`。端口 1010 低于 1024，若运行环境禁止绑定低端口，请修改配置中的 `port` 并同步更新客户端地址。

```bash
curl -fsS http://127.0.0.1:1010/health
curl -fsS http://127.0.0.1:1010/v1/models
curl -fsS http://127.0.0.1:1010/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8","prompt":"请计算 17 乘以 23。","temperature":0,"max_tokens":32}'
```

**融合服务的标准输出和错误输出会实时显示在启动终端**，同时保存到 `artifacts/logs/pd_fusion/<时间戳>_<短提交号>/fused.log`。在启动终端按 Ctrl+C 会停止本次启动的服务、EngineCore 和工作进程。

融合和分离部署的日志目录都保留启动时间（精确到微秒），并在末尾追加本项目当前 Git 提交号的前 12 位。每份日志首行用 `commit` 记录本项目的完整提交号，同时记录 vLLM 和 vLLM-Ascend 的版本、路径及提交号（`vllm_commit`、`ascend_commit`）。无法获取的字段显示 `unknown`，不影响启动。

默认配置的启动参数应显示 `"variant": "candidate"`。检查 `ReplaySSM pid=... role=fused variant=candidate` 以及首次推测解码时的 `ReplaySSM commit_context=... layout=GDNReplayLayout(...)`，确认工作进程加载了插件并绑定了延迟写回布局。[服务冒烟测试](docs/serving.md#smoke)还会检查推测解码计数及重复请求的输出。

<a id="native-serve"></a>

## 原生 vLLM 对照

```bash
bash scripts/install_serve.sh --variant native
```

这条命令使用当前 Python 直接执行 vLLM 命令行入口。**`native` 保留配置中的 `use_replayssm`，忽略 `defer_flush`。** 使用默认配置时，它等价于在 0、1 号卡运行[下方带有 `--use-replayssm` 的原生命令](#upstream-replayssm)。在配置文件中删除 `use_replayssm` 或将它设为 `false`，启动器就会省略该参数。可用 `bash scripts/install_serve.sh --variant native --plan` 检查实际参数。

原生模式跳过本项目的插件注册、接口检查和缓存目录设置。默认稠密模型保持 vLLM 自身的监听地址和精度默认值。**原生服务可能监听外部网络接口**，请确认访问范围。若仅允许本机访问，在配置文件中显式设置 `"host": "127.0.0.1"`。

<a id="upstream-replayssm"></a>

## 直接启动 vLLM 原有的 ReplaySSM

先停止占用相同设备及端口的服务，直接调用上游的 `vllm serve --use-replayssm`。下面的原生命令省略本项目专用的 `replayssm_config`。

```bash
export MODEL_PATH=/mnt/share/weight/Qwen3.8-27B
ASCEND_RT_VISIBLE_DEVICES=0,1 "${REPLAYSSM_PYTHON:-python3}" \
    -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --api-server-count 1 --served-model-name qwen3.8 --port 1010 \
    --tensor-parallel-size 2 --data-parallel-size 1 \
    --max-num-seqs 64 --use-replayssm --seed 1024 --enable-prefix-caching \
    --max-model-len 133120 --async-scheduling --max-num-batched-tokens 2048 \
    --trust-remote-code --allowed-local-media-path / \
    --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":7}' \
    --mm-processor-cache-gb 0 --mm-encoder-tp-mode data \
    --distributed-executor-backend mp --no-disable-hybrid-kv-cache-manager \
    --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --reasoning-parser qwen3 --all2all-backend allgather_reducescatter \
    --gpu-memory-utilization 0.92
```

此时 vLLM-Ascend 自己初始化 ReplaySSM。即使以前安装过本项目，直接启动的 vLLM 也没有项目启动标记，插件不会修改上游实现。无需卸载插件或手动设置 `VLLM_PLUGINS`。去掉 `--use-replayssm` 即可关闭上游 ReplaySSM。

## 切换模型、推测深度和部署方式

| 配置项 | 稠密模型 | 混合专家模型（MoE） |
| --- | --- | --- |
| 模型配置 | [Qwen3.8-27B](configs/qwen38_27b.json) | [Qwen3.6-35B-A3B](configs/qwen36_35b_a3b.json) |
| API 模型名 | `qwen3.8` | `qwen3.6` |
| 融合部署的张量并行度、设备与端口 | TP2，0、1 号卡，1010 | TP4，0–3 号卡，8989 |
| 每卡的 GDN 键头数 / 值头数 | 8 / 24 | 4 / 8 |
| MTP7 下每层每页的回放缓冲区字节数 | 230,944 | 86,560 |

本项目启用 ReplaySSM 时，两套配置均使用 DP1、128 维注意力头、BF16 激活和卷积状态、FP32 状态检查点、对齐的前缀缓存和 `FULL_DECODE_ONLY` 图模式。可用 `--mtp 3` 改为 MTP3，或用 `--eager` 关闭图捕获。

启动另一组服务前，先用 Ctrl+C 停止占用相同设备或端口的进程。例如，以下命令启动 MoE 模型并改用 MTP3。

```bash
bash scripts/install_serve.sh --config configs/qwen36_35b_a3b.json \
    --model /models/Qwen3.6-35B-A3B --variant candidate --mtp 3
```

<a id="pd-split"></a>

## 在四张 A3 卡上启动 PD 分离部署

先停止占用 0、1 号卡或 1010 端口的融合服务，并准备好 Mooncake。分离部署独立读取 [configs/target_pd_split.json](configs/target_pd_split.json)。**启动前请核对 `env.NETWORK_CARD_NAME` 和 `proxy.script`**，默认网卡为 `enp209s0f3`，代理脚本为 `/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`。

| 进程 | 物理 NPU | HTTP 端口 | Mooncake 起始端口 | 日志文件 |
| --- | --- | --- | --- | --- |
| 预填充 P | 0、1 | 9510 | 53000 | `prefill.log` |
| 解码 D | 2、3 | 8900 | 58010 | `decode.log` |
| 代理 | 无 | 1010 | 无 | `proxy.log` |

P 和 D 均使用 Qwen3.8-27B、TP2、DP1、MTP7 和按请求延迟写回。两端关闭前缀缓存，每批最多 16,384 个词元，最大并发序列数分别为 64 和 32。用同一脚本预览并启动三个进程。

```bash
bash scripts/install_serve.sh --pd-split --plan
bash scripts/install_serve.sh --pd-split
```

**分离部署的启动终端实时显示代理日志**，P 和 D 的常规日志只写入各自的文件。三份日志都保存在 `artifacts/logs/pd_split/<时间戳>_<短提交号>/` 下，终端会打印路径。加上 `--log-dir /path/to/logs` 可替换日志根目录，融合和分离部署仍分别使用 `pd_fusion/` 和 `pd_split/`。

**任一端报错，整组停止。** 使用 `--pd-split` 时，启动器持续监控 P、D 和代理。任一服务提前退出、输出 `ERROR`、`CRITICAL`、`FATAL` 级别日志、打印 Python 异常栈或在访问日志中记录推理请求返回 HTTP 5xx 时，终端会标出出错角色、日志路径和可用的错误信息。启动器会停止整组并返回非零状态。普通重试警告不会触发停机。

在启动终端按 Ctrl+C 也会停止本次启动的 P、D、代理及其工作进程。启动器先请求进程退出，最多等待 3 秒后强制清理，等待期间再次按 Ctrl+C 可立即强制清理。

在另一个终端分别检查 P、D 和代理，再将请求发到 **代理端口 1010**。代理的 `/healthcheck` 只返回实例登记情况，两个后端的 `/health` 都成功后才能确认服务就绪。

```bash
curl -fsS http://127.0.0.1:9510/health
curl -fsS http://127.0.0.1:8900/health
curl -fsS http://127.0.0.1:1010/healthcheck
curl -fsS http://127.0.0.1:1010/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8","prompt":"请计算 17 乘以 23。","temperature":0,"max_tokens":32}'
```

要对比上游 ReplaySSM，停止当前服务后运行 `bash scripts/install_serve.sh --pd-split --variant native`。两端都保留 `--use-replayssm` 和昇腾优化参数。接入外部路由器时仍可[单独启动 P、D](docs/serving.md#split-pd)，并用[冒烟测试](docs/serving.md#smoke)核对 Mooncake 缓存传输。

## 写回策略与对照模式

服务启动和性能对比只提供 `native` 和 `candidate` 两种模式。未指定模式或指定 `--variant candidate` 时，启动器按下表选择实现。显式指定 `--variant native` 始终使用上游实现。

| `use_replayssm` | `defer_flush` | 生效模式 | 行为 |
| --- | --- | --- | --- |
| `true` | `true` | `candidate`（默认） | 启用插件，每个请求独立决定何时写回检查点 |
| `true` | `false` 或缺失 | `native` | 原生 vLLM，带 `--use-replayssm` |
| `false` 或缺失 | 任意 | `native` | 原生 vLLM，省略 `--use-replayssm` |

设推测深度为 D，已有 P 步已接受但尚未写回，本轮接受 A 步（包含目标词元）。[提交计划内核](replayssm_ascend/kernels/mamba/prepare_commit_plan.py)在 **P + A ≥ D**、到达缓存块对齐边界或目标状态页变化时写回。否则保留已接受的前缀，下轮验证前回放。被拒绝的草稿不参与回放，卷积历史每轮都随已接受的前缀更新。

每个请求使用固定阈值 D。[缓冲区](replayssm_ascend/layout.py)可容纳 2D 步，验证时须为本轮最多 D + 1 步留出空间，所以 P 最多为 D − 1。以 MTP3 为例，最多保留两步，下一轮再接受一步就会写回。

<a id="cpu-checks"></a>

## 本地开发与验证

首次克隆后，在项目根目录初始化四个只读参考子模块。已有主仓库的开发者只需执行最后一条命令。仅运行服务时可跳过子模块。

```bash
git clone https://github.com/largeword/New-ReplaySSM-Ascend.git
cd New-ReplaySSM-Ascend
git submodule update --init --jobs 4
```

在 Linux x86-64 上，项目级 uv 环境使用 Python 3.12 和 CPU 版 vLLM 0.36.0、PyTorch 2.14.0、Triton 3.8.0。在独立的开发终端中执行以下命令。

```bash
uv sync --locked
uv run --locked python -m replayssm_ascend.serve --plan
bash scripts/test_cpu.sh
```

CPU 脚本先检查缓冲区容量和写回条件，再并行运行单元测试与 Triton 解释器测试。它按可用 CPU 数和每个进程约 1 GiB 的可用内存分配任务，可用 `TEST_JOBS` 调整。结果保存在 `artifacts/`。测试固定使用 Triton 的 CPU 后端，直接读取已检出的上游源码，核对 A3 镜像所选版本、vLLM 子模块和 CPU 安装包。缺少参考源码时测试会报错。

本地 CANN 9.3 [功能仿真](docs/simulation.md)使用独立的 `.venv-sim` 环境。加载 CANN 环境后执行以下命令。

```bash
bash scripts/setup_simulator.sh
bash scripts/test_simulator_matrix.sh
```

七组用例覆盖稠密模型的 TP2、TP4 和 MoE 模型的 TP4 单卡张量形状，以及 MTP3、MTP7，使用独立的 FP64 递推结果校验内核。共享仿真器报告的设备是 Ascend910B4，编译目标是 Ascend910_9391。详见[本地仿真结果](docs/simulation.md#local-results)。实际 A3 服务、图回放、跨进程缓存传输和吞吐量仍需在真机上验证，操作方法见[性能对比](docs/performance.md#service)。

## 源码来源

| 来源 | 提交 | 用途 |
| --- | --- | --- |
| `reference/Ascend-Harness` | `5105f0866133cf5593baaa108eab8df6e86fefe5` | 开发指南、模板和补充检查 |
| `reference/replayssm-flush-buffer-ysm` | `190368cd3df13bebf0cb8eb955c6336c38ccd788` | 回放内核、缓存布局和提交逻辑 |
| `reference/vllm`（`v0.36.0`） | `770a0d5eab903ce8c34f7fd24334cb190dabae94` | 第二版模型运行器、推测解码元数据和插件接口 |
| `reference/vllm-ascend`（`main`） | `46cf39f63e4bcc1174e1a92524df0f2ab5b00073` | 昇腾 GDN 前向计算、工作进程和 Mooncake 传输接口 |

## 手动更新开发基线

1. 在开发机执行 `git -C reference/vllm-ascend fetch origin main` 和 `git -C reference/vllm-ascend switch --detach FETCH_HEAD`，记录新提交。
2. 读取该提交的 `Dockerfile.a3`。优先使用非空的 `VLLM_COMMIT`，否则使用 `VLLM_TAG`。在 `reference/vllm` 中获取并检出这个提交或标签。
3. 更新 `pyproject.toml` 中的 CPU 包和索引，执行 `uv lock`、`uv sync --locked`，再运行上面的 CPU 测试和 CANN 仿真。配套 CPU 包尚未发布时应保留上一次验证过的版本组合。
4. 在配套 A3 环境对比两种运行模式的融合、分离服务。核对词元、图回放和 Mooncake 传输后，一起记录两个子模块提交、依赖锁文件和验证结果。

运行服务不依赖 `reference/` 目录。项目的 CannBot 工作流与 Ascend-Harness 核查方法见[项目验证说明](.harness/ReplaySSM.md)。许可条款见 [Apache-2.0 许可证](LICENSE)。
