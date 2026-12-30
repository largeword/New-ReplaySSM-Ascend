# 在昇腾 A3 上部署 ReplaySSM

从项目根目录执行下列命令。每次启动都会在前台运行一个兼容 OpenAI API 的 vLLM 服务。启动器和工作进程使用指定 Python 环境中的昇腾运行时和 ReplaySSM 插件，运行时无需读取 `reference/`。

## 预览启动配置

`--plan` 只打印解析后的配置、传给 vLLM 的参数和启动时设置的环境变量，随后退出。预览无需模型权重、PyTorch 或 NPU，也不会检查运行时、模型路径、端口和显存是否可用。**实际启动时请去掉 `--plan`。**

```bash
bash scripts/install_serve.sh --plan
bash scripts/install_serve.sh --config configs/qwen36_35b_a3b.json --variant immediate --mtp 3 --eager --plan
```

默认读取 `configs/target.json`，其初始内容与 `configs/qwen38_27b.json` 相同。用 `--variant` 选择运行模式。

| 模式 | GDN 状态写回策略 |
| --- | --- |
| `candidate`（默认） | 启用 ReplaySSM。每个请求累计接受的步数达到推测深度时写回检查点，遇到对齐块边界或目标页切换时提前写回。 |
| `immediate` | 启用 ReplaySSM，每轮写回检查点。 |
| `native` | 使用原生 vLLM-Ascend，保留 MTP，关闭 ReplaySSM。 |

若要直接使用 vLLM-Ascend 原有的 ReplaySSM，请使用[上游启动命令](../README.md#upstream-replayssm)。`--variant native` 会关闭 ReplaySSM，`--variant immediate` 会启用本项目的每轮写回实现。

`candidate` 和 `immediate` 模式会向 vLLM 传入 `--use-replayssm`。启动器为所有工作进程设置 `REPLAYSSM_VARIANT`，并在 vLLM 初始化硬件平台前注册插件。固定版本的 vLLM-Ascend 无需在 `additional_config` 中添加 ReplaySSM 字段。`native` 模式会清除该环境变量并排除外部插件。

各模式和角色分别使用独立的 vLLM 与 Triton 缓存目录。目录名取决于生效的配置、插件源码和运行时版本。启动失败时，脚本以非零状态码退出。

## 启动预填充和解码融合部署的服务

先按 [A3 环境与插件安装说明](../README.md#a3-serve) 准备好推理环境。将 `REPLAYSSM_PYTHON` 设为该环境的 Python 解释器绝对路径，并替换示例中的模型路径。

```bash
export REPLAYSSM_PYTHON=/path/to/ascend-env/bin/python
bash scripts/install_serve.sh --config configs/target.json --variant candidate --model /models/Qwen3.8-27B
```

脚本通过 `uv run --no-sync -- "$REPLAYSSM_PYTHON"` 调用指定解释器，保留该环境已安装的依赖。未设置此变量时，脚本会在项目本地环境中执行 `uv run --no-sync`。项目默认的 CPU 环境可用于预览和测试，启动服务需要昇腾运行时。

等引擎就绪后，在另一个终端检查健康状态并发送请求。

```bash
curl -fsS http://127.0.0.1:8989/health
curl -fsS http://127.0.0.1:8989/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8","prompt":"17 乘以 23 等于多少？","max_tokens":32,"temperature":0}'
```

如需复用设备或端口，先在服务终端按 Ctrl+C 停止当前进程。进行对照测试时，保持其余配置一致，分别用 `--variant native` 和 `--variant immediate` 启动新进程。

## 修改服务配置

- `model` 应指向带有 MTP 权重的本地模型目录或模型 ID。启动参数 `--model` 只覆盖这一项。客户端请求中的 `model` 应填写 `served_model_name` 指定的服务别名。
- `devices` 应列出 TP × DP 个互不重复的物理 NPU 编号。启动器将其写入 `ASCEND_RT_VISIBLE_DEVICES`。默认 TP 为 4，DP 为 1。GDN 的键头数和值头数都必须能被 TP 整除。流水线并行度、预填充上下文并行度和解码上下文并行度均设为 1。
- 三种模式均使用 BF16 激活和卷积状态、FP32 SSM 检查点。默认每轮生成 7 个 MTP 草稿词元。可通过 `--mtp 3` 或 `--mtp 7` 临时覆盖 `speculative_config.num_speculative_tokens`。
- 开启前缀缓存时使用 `enable_prefix_caching=true` 和 `mamba_cache_mode="align"`，关闭时分别使用 `false` 和 `"none"`。vLLM 0.34 根据前缀缓存开关确定 Mamba 缓存模式。每个对齐块至少要容纳全部草稿词元和一个目标词元。
- 默认使用 `FULL_DECODE_ONLY`。若要关闭图捕获，传入 `--eager` 或设置 `enforce_eager=true`。默认上下文长度上限为 32,768 个词元，最多同时处理 32 条序列，每批次最多处理 8,192 个词元。可根据可用显存调整这些上限和 `gpu_memory_utilization`。

<a id="split-pd"></a>

## 在单机上分离预填充和解码

先在昇腾环境中配置 Mooncake 传输组件，并停止占用预填充设备的融合部署服务。在两个终端中分别设置相同的 `REPLAYSSM_PYTHON`，确保两端使用相同的模型权重、运行模式和配置文件。

在第一个终端启动预填充服务（Prefill）。

```bash
bash scripts/install_serve.sh --role prefill --variant candidate --model /models/Qwen3.8-27B
```

在第二个终端启动解码服务（Decode）。

```bash
bash scripts/install_serve.sh --role decode --variant candidate --model /models/Qwen3.8-27B
```

| 角色 | 物理 NPU 编号 | HTTP 端口 | Mooncake 端口（TP4、DP1） |
| --- | --- | --- | --- |
| 预填充端（生产者） | 0–3 | 8990 | 36000–36004 |
| 解码端（消费者） | 4–7 | 8991 | 37000–37004 |

`mooncake.prefill` 和 `mooncake.decode` 分别覆盖融合部署的设备与端口，两端共用 TP、DP、MTP 深度和缓存设置。从各自的 `kv_port` 开始，为 TP × DP 个工作进程预留握手端口，再为 DP 个调度器预留端口。两组端口和 HTTP 端口不能重叠。`MooncakeConnectorV2` 使用拉取模式，设置 `use_layerwise=false`。

外部路由器或测试客户端先把提示词发给预填充端，请求中设置 `max_tokens=1` 和 `kv_transfer_params={"do_remote_decode":true}`。随后把相同的提示词、预填充端返回的 `kv_transfer_params` 和期望的生成长度发给解码端。只收到生成结果还不足以证明分离部署已生效，需核对两端的传输记录。

<a id="smoke"></a>

## 验证运行中的服务

在项目的 CPU 环境中运行冒烟测试。测试前暂停其他请求，避免进程级计数器受到干扰。下面默认使用服务别名 `qwen3.8`，测试 MoE 模型时加上 `--model qwen3.6`。

融合部署使用以下命令。

```bash
uv run --locked python tests/e2e/smoke.py --url http://127.0.0.1:8989
```

分离部署使用以下命令。

```bash
uv run --locked python tests/e2e/smoke.py --prefill-url http://127.0.0.1:8990 --url http://127.0.0.1:8991
```

客户端会检查服务是否就绪、模型别名是否匹配，并用 8,193 个词元的合成提示词跨过默认的 8,192 词元批次边界。它会比较首次请求与重复前缀请求在贪心解码下输出的 16 个词元 ID。两种部署都要求推测草稿计数器增长。若上下文较短，可调整 `--prompt-tokens` 和 `--max-tokens`。

分离部署还会检查预填充端返回的块元数据，并确认它为解码端留出了最后一个提示词元。在发送任何本地对照请求之前，解码端的 `vllm:external_prefix_cache_hits_total` 和 `vllm:spec_decode_num_drafts_total` 都必须增长。随后客户端更换 `cache_salt`，让解码端在本地重新执行预填充，并逐个比较本地和远端生成的词元 ID。测试通过时输出 JSON，失败时以非零状态码退出。
