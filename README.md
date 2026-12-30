# 昇腾 A3 上的 ReplaySSM

本项目通过外部插件为 vLLM 的 Qwen GDN 层增加按请求延迟写回状态的功能，无需修改 vLLM 或 vLLM-Ascend 源码。安装插件后，启动方式决定使用哪套实现。

| 目标 | 启动入口 |
| --- | --- |
| [本项目的延迟写回](#a3-serve) | `bash scripts/install_serve.sh --variant candidate` |
| [vLLM-Ascend 原有的 ReplaySSM](#upstream-replayssm) | `vllm serve "$MODEL_PATH" --use-replayssm`，还需指定下文的 MTP 等参数 |

<a id="a3-serve"></a>

## 在 A3 上启动启用 ReplaySSM 的 vLLM

以下命令均从项目根目录执行。默认使用 4 张 A3 卡、Qwen3.8-27B、MTP7 和预填充与解码合并部署（PD 融合）。如果只想在 CPU 上查看启动参数，可直接跳到[本地开发与验证](#cpu-checks)。

### 1. 准备 A3 环境并安装插件

使用已配置驱动、CANN 9.3、Python 3.12、uv、torch-npu、Triton-Ascend 和 FLA 的 A3 环境。该环境需要安装以下两个版本。

- vLLM `v0.34.0`，按昇腾构建方式设置 `VLLM_TARGET_DEVICE=empty`。
- vLLM-Ascend `releases/v0.34.0`，固定提交 `8c12664c734311932338b40358ce8237efa27ae3`，构建目标为 `SOC_VERSION=ascend910_9391`。可以用这个提交中的 `Dockerfile.a3` 准备环境。分离部署还需要 Mooncake。

将下面的解释器和模型路径改为本机实际路径。`REPLAYSSM_PYTHON` 必须指向已安装上述昇腾运行时的 Python。模型目录应包含 MTP 权重。

```bash
export REPLAYSSM_PYTHON=/path/to/ascend-env/bin/python
export MODEL_PATH=/models/Qwen3.8-27B

uv pip install --python "$REPLAYSSM_PYTHON" --no-deps -e .
```

安装命令将 `replayssm_ascend` 注册到该环境的 `vllm.general_plugins`，使独立启动的工作进程也能发现插件。每个新终端都需要重新设置这两个环境变量。项目的 CPU 开发依赖和仿真依赖应分别保留在本地独立环境中。

### 2. 预览参数并启动服务

默认配置在 [configs/target.json](configs/target.json)。可以先执行下面的可选命令检查模型、设备、端口和传给 vLLM 的参数。

```bash
bash scripts/install_serve.sh --config configs/target.json \
    --variant candidate --role fused --model "$MODEL_PATH" --plan
```

**`--plan` 只打印启动配置并退出。** 它不会加载权重、分配 NPU 显存或启动 HTTP 服务，也不会验证运行时是否可用。

正式启动时去掉 `--plan`，在前台运行以下命令。

```bash
bash scripts/install_serve.sh --config configs/target.json \
    --variant candidate --role fused --model "$MODEL_PATH"
```

[启动入口](replayssm_ascend/serve.py) 设置可见设备和 `REPLAYSSM_VARIANT=candidate`，在 vLLM 初始化平台前调用 [`register()`](replayssm_ascend/plugin.py)。插件检查版本和[关键源码文件的哈希值](replayssm_ascend/integration/release.py)，再接入 GDN 前向计算、状态提交和缓存复制。最后启动器调用带有 `--use-replayssm` 的 `vllm serve`。仅向原生 `vllm serve` 传入该参数，不能单独启用本项目的延迟写回策略。

### 3. 确认服务已启动

在另一个终端检查健康状态和模型列表，再发送一次请求。默认端口为 `8989`。请求中的模型名使用配置里的 `served_model_name`。

```bash
curl -fsS http://127.0.0.1:8989/health
curl -fsS http://127.0.0.1:8989/v1/models
curl -fsS http://127.0.0.1:8989/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8","prompt":"请计算 17 乘以 23。","temperature":0,"max_tokens":32}'
```

启动输出中的 `[replayssm]` 行应显示 `"variant": "candidate"`。在 INFO 级别的日志中，检查 `ReplaySSM pid=... variant=candidate` 以及首次推测解码时的 `ReplaySSM commit=... layout=GDNReplayLayout(...)`，确认工作进程加载了插件并绑定了延迟写回布局。[服务冒烟测试](docs/serving.md#smoke)还会检查推测解码计数及重复请求的输出。

<a id="upstream-replayssm"></a>

## 直接启动 vLLM 原有的 ReplaySSM

安装插件后，仍可直接运行上游的 `vllm serve --use-replayssm`。使用同一套 A3 环境和模型路径，先停止占用相同设备及端口的服务。下面通过 uv 调用该环境的 vLLM 命令行入口，绕过本项目启动器。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 uv run --no-sync -- "$REPLAYSSM_PYTHON" \
    -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name qwen3.8 --host 127.0.0.1 --port 8989 \
    --tensor-parallel-size 4 --dtype bfloat16 \
    --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 \
    --enable-prefix-caching --use-replayssm \
    --speculative-config '{"method":"mtp","num_speculative_tokens":7}'
```

此时 vLLM-Ascend 自己初始化 ReplaySSM。vLLM 可以发现已安装的插件，但本项目没有为该进程设置启动标记，插件不会修改上游实现。无需卸载插件或手动设置 `VLLM_PLUGINS`。去掉 `--use-replayssm` 即可关闭上游 ReplaySSM。

注意区分本项目的两个对照模式。`--variant native` 会关闭 ReplaySSM，`--variant immediate` 则使用本项目的每轮写回实现。要验证上游原版，请使用本节的直接启动命令。

## 切换模型、推测深度和部署方式

| 配置项 | 稠密模型 | 混合专家模型（MoE） |
| --- | --- | --- |
| 模型配置 | [Qwen3.8-27B](configs/qwen38_27b.json) | [Qwen3.6-35B-A3B](configs/qwen36_35b_a3b.json) |
| API 模型名 | `qwen3.8` | `qwen3.6` |
| TP4 下每卡的 GDN 键头数 / 值头数 | 4 / 12 | 4 / 8 |
| MTP7 下每层每页的回放缓冲区字节数 | 115,488 | 86,560 |

两套配置均使用 TP4、DP1、128 维注意力头、BF16 激活和卷积状态、FP32 状态检查点、对齐的前缀缓存和 `FULL_DECODE_ONLY` 图模式。可用 `--mtp 3` 改为 MTP3，或用 `--eager` 关闭图捕获。

启动另一组服务前，先用 Ctrl+C 停止占用相同设备或端口的进程。例如，以下命令启动 MoE 模型并改用 MTP3。

```bash
bash scripts/install_serve.sh --config configs/qwen36_35b_a3b.json \
    --model /models/Qwen3.6-35B-A3B --variant candidate --mtp 3
```

[PD 分离部署](docs/serving.md#split-pd)使用 Mooncake 拉取缓存。以稠密模型为例，在两个终端分别执行下面两条命令。两端应使用相同的模型、TP、MTP 深度和插件模式。

```bash
# 终端一，预填充服务使用 0–3 号卡，监听 8990 端口
bash scripts/install_serve.sh --role prefill --variant candidate --model "$MODEL_PATH"

# 终端二，解码服务使用 4–7 号卡，监听 8991 端口
bash scripts/install_serve.sh --role decode --variant candidate --model "$MODEL_PATH"
```

两个服务独立运行。外部路由器或[冒烟测试客户端](tests/e2e/smoke.py)将预填充响应中的 `kv_transfer_params` 转交给解码服务。

## 写回策略与对照模式

| `--variant` | 行为 |
| --- | --- |
| `candidate`（默认） | 启用 ReplaySSM，每个请求独立决定何时写回检查点 |
| `immediate` | 启用 ReplaySSM，每轮都写回接受的状态 |
| `native` | 使用原生 vLLM-Ascend，关闭 ReplaySSM |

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

在 Linux x86-64 上，项目级 uv 环境使用 Python 3.12 和 CPU 版 vLLM 0.34.0、PyTorch 2.14.0、Triton 3.8.0。在独立的开发终端中执行以下命令。

```bash
uv sync --locked
bash scripts/install_serve.sh --plan
bash scripts/test_cpu.sh
```

CPU 脚本先检查缓冲区容量和写回条件，再并行运行单元测试与 Triton 解释器测试。它按可用 CPU 数和每个进程约 1 GiB 的可用内存分配任务，可用 `TEST_JOBS` 调整。结果保存在 `artifacts/`。兼容性测试通过 `git show` 读取指定提交，缺少 `reference/vllm-ascend` 时会跳过相关用例。

本地 CANN 9.3 [功能仿真](docs/simulation.md)使用独立的 `.venv-sim` 环境。加载 CANN 环境后执行以下命令。

```bash
bash scripts/setup_simulator.sh
bash scripts/test_simulator_matrix.sh
```

五组用例覆盖两种模型的单卡张量形状和 MTP3、MTP7，使用独立的 FP64 递推结果校验内核。共享仿真器报告的设备是 Ascend910B4，编译目标是 Ascend910_9391。详见[本地仿真结果](docs/simulation.md#local-results)。实际 A3 服务、图回放、跨进程缓存传输和吞吐量仍需在真机上验证，操作方法见[性能对比](docs/performance.md#service)。

## 源码来源

| 来源 | 提交 | 用途 |
| --- | --- | --- |
| `reference/Ascend-Harness` | `5105f0866133cf5593baaa108eab8df6e86fefe5` | 开发指南、模板和补充检查 |
| `reference/replayssm-flush-buffer-ysm` | `190368cd3df13bebf0cb8eb955c6336c38ccd788` | 回放内核、缓存布局和提交逻辑 |
| `reference/vllm`（`v0.34.0`） | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | 第二版模型运行器、推测解码元数据和插件接口 |
| `reference/vllm-ascend`（`releases/v0.34.0`） | `8c12664c734311932338b40358ce8237efa27ae3` | 昇腾 GDN 前向计算、工作进程和 Mooncake 传输接口 |

运行服务不依赖 `reference/` 目录。更换昇腾版本前需重新检查接入点并运行兼容性测试。项目的 CannBot 工作流与 Ascend-Harness 核查方法见[项目验证说明](.harness/ReplaySSM.md)。许可条款见 [Apache-2.0 许可证](LICENSE)。
