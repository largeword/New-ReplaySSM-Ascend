# 在昇腾 A3 上部署 ReplaySSM

从项目根目录执行下列命令。启动器直接使用真机昇腾环境中的 Python，前台运行兼容 OpenAI API 的 vLLM 服务，无需安装本项目、安装 uv 或拉取 `reference/` 目录。默认在 0、1 号卡上启动 Qwen3.8-27B，服务地址为 `http://127.0.0.1:1010`。

## 预览启动配置

`--plan` 只打印解析后的配置、传给 vLLM 的参数和启动时设置的环境变量，随后退出。预览无需模型权重、PyTorch 或 NPU，也不会检查运行时、模型路径、端口和显存是否可用。**实际启动时请去掉 `--plan`。**

```bash
bash scripts/install_serve.sh --plan
bash scripts/install_serve.sh --config configs/qwen36_35b_a3b.json --variant native --mtp 3 --eager --plan
```

融合部署默认读取 [configs/target.json](../configs/target.json)，初始内容与 [configs/qwen38_27b.json](../configs/qwen38_27b.json) 相同。分离部署默认读取 [configs/target_pd_split.json](../configs/target_pd_split.json)。各自文件中的两个开关决定默认运行模式。

| `use_replayssm` | `additional_config.replayssm_config.defer_flush` | 生效模式与写回行为 |
| --- | --- | --- |
| `true` | `true` | `candidate`（项目默认）。每个请求累计接受的步数达到推测深度时写回检查点，遇到对齐块边界或目标页切换时提前写回。 |
| `true` | `false` 或省略 | `native`。向上游 vLLM 传入 `--use-replayssm`，由 vLLM-Ascend 初始化原有的 ReplaySSM。 |
| `false` 或省略 | 任意值 | `native`。使用原生 vLLM-Ascend，保留 MTP，关闭 ReplaySSM。 |

启动器提供 `native` 和 `candidate` 两种模式。**`--variant native` 保留配置文件中的 `use_replayssm` 设置**，忽略延迟写回开关及命令行对该开关的覆盖。若要完全关闭 ReplaySSM，需在配置文件中将 `use_replayssm` 设为 `false` 或删除该字段。

未指定 `--variant native` 且 `use_replayssm=true` 时，可通过项目启动器的 `--additional-config` 临时覆盖文件中的 `replayssm_config`。只有两个开关都为 `true` 时才启用 `candidate`。任一开关关闭或缺失时，即使指定 `--variant candidate`，服务仍按 `native` 启动。

启动器解析 `replayssm_config`，将生效模式传递给工作进程。预览中的 `config.additional_config` 保留启用延迟写回的配置，实际传给 vLLM 的 `vllm_argv` 只包含上游选项。融合部署默认省略 `--additional-config`，分离部署保留 `enable_fused_mc2`、`enable_cpu_binding` 和 `enable_flashcomm1`。这样 MTP 草稿模型可以沿用上游的严格配置校验。

使用项目默认配置时，下面前两条命令均预览上游 ReplaySSM，最后一条预览项目延迟写回。

```bash
bash scripts/install_serve.sh --additional-config '{"replayssm_config":{"defer_flush":false}}' --plan
bash scripts/install_serve.sh --variant native --plan
bash scripts/install_serve.sh --additional-config '{"replayssm_config":{"defer_flush":true}}' --plan
```

`native` 直接调用当前 Python 解释器的 `vllm.entrypoints.cli.main`。启动器设置 `ASCEND_RT_VISIBLE_DEVICES`，沿用上游的插件发现机制和缓存环境，不启用本项目的插件，也不向上游传入 `replayssm_config`。直接启动上游 ReplaySSM 的等价命令见 [README](../README.md#upstream-replayssm)。

只有 `candidate` 启用本项目插件。主进程、EngineCore 和工作进程直接使用当前仓库的源码。主进程在 vLLM 初始化硬件平台前注册 Hook，`spawn` 子进程在导入运行目标前注册，`fork` 子进程继承已有 Hook。启动器按角色、配置、项目源码以及上游版本和可获取的提交号隔离 vLLM 与 Triton 缓存。`--plan` 中的 `VLLM_PLUGINS` 无需列出 `replayssm_ascend`，项目启动入口会直接执行注册。

本次基线是 vLLM-Ascend `main` 提交 `46cf39f63` 和其 A3 镜像配套的 vLLM `v0.36.0`。候选模式允许其他接口兼容的版本。启动时先确认所需的 vLLM-Ascend 模块存在，加载时再检查 Hook 依赖的类、方法和调用参数。仅预填充和解码角色启用 Mooncake 传输检查。遇到 `Incompatible Ascend module` 时，按报错中的模块路径、接口名或缺少的参数排查。可选参数、注释或无关配置的变化不会因文件内容不同而触发报错。接口检查无法验证算子语义和数值结果，部署新版本后仍需执行[冒烟测试](#smoke)。

默认稠密配置省略了 `host`、`dtype`、`mamba_cache_dtype` 和 `mamba_ssm_cache_dtype`。`native` 沿用 vLLM 的默认值，若在配置文件中显式指定则按文件传入。`candidate` 默认监听 `127.0.0.1`，显式传入项目所需的计算和缓存精度。可用 `--plan` 核对生效的 `variant`、`vllm_argv` 和 `env`。

**启动前请确认访问范围。** 默认稠密配置启用 `trust_remote_code`，并将 `allowed_local_media_path` 设为 `/`，允许服务读取其进程有权访问的本地媒体文件。这两项设置在两种模式下均生效。请只加载可信模型，限制客户端访问，并核实实际监听地址。无需本地媒体时可删除该路径设置，或将其收窄到专用目录。

## 启动预填充和解码融合部署的服务

先按 [A3 环境说明](../README.md#a3-serve) 准备好推理环境。默认权重目录为 `/mnt/share/weight/Qwen3.8-27B`，可用 `--model` 覆盖。

```bash
bash scripts/install_serve.sh
```

脚本直接执行 `python3 -m replayssm_ascend.serve`，找不到 `python3` 时使用 `python`。如需指定解释器，在启动前执行 `export REPLAYSSM_PYTHON=/path/to/ascend-env/bin/python`。显式指定的解释器不可用时，脚本会报错退出。

等引擎就绪后，在另一个终端检查健康状态并发送请求。

```bash
curl -fsS http://127.0.0.1:1010/health
curl -fsS http://127.0.0.1:1010/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8","prompt":"17 乘以 23 等于多少？","max_tokens":32,"temperature":0}'
```

启动终端实时显示融合服务的标准输出和错误输出，并保存到 `artifacts/logs/pd_fusion/<时间戳>_<短提交号>/fused.log`。如需复用设备或端口，先在服务终端按 Ctrl+C 停止本次启动的服务、EngineCore 和工作进程。进行对照测试时，使用同一份两个开关都已开启的配置，分别用 `--variant native` 和 `--variant candidate` 启动新进程。

融合与分离部署的目录名都包含精确到微秒的启动时间和当前项目 Git 提交号的前 12 位。每份日志首行的 `commit` 是项目完整提交号。同一行记录 `vllm_version`、`vllm_commit`、`ascend_version`、`ascend_commit` 和两个包的路径。候选模式在各进程注册插件时再次输出这些信息。启动器直接读取 Git 元数据，安装包也可提供短提交号，无需安装 Git。缺少元数据时使用 `unknown`。提交号反映当前 `HEAD`，不包含未提交的修改。

## 修改服务配置

| 融合部署配置 | Qwen3.8-27B（默认） | Qwen3.6-35B-A3B（MoE） |
| --- | --- | --- |
| 配置文件 | `configs/target.json` | `configs/qwen36_35b_a3b.json` |
| 服务别名、端口 | `qwen3.8`，1010 | `qwen3.6`，8989 |
| 设备与并行度 | 0、1 号卡，TP2、DP1 | 0–3 号卡，TP4、DP1 |
| 上下文长度上限 | 133,120 | 32,768 |
| 最大序列数 | 64 | 32 |
| 每批词元上限 | 2,048 | 8,192 |
| 显存使用比例 | 0.92 | 0.9 |
| MTP 方法与深度 | `qwen3_5_mtp`，7 | `mtp`，7 |

- `model` 应指向带有 MTP 权重的本地模型目录或模型 ID。启动参数 `--model` 只覆盖这一项。客户端请求中的 `model` 应填写 `served_model_name` 指定的服务别名。
- `devices` 应列出 TP × DP 个互不重复的物理 NPU 编号。启动器将其写入 `ASCEND_RT_VISIBLE_DEVICES`。GDN 的键头数和值头数都必须能被 TP 整除。
- 项目插件使用 BF16 激活和卷积状态、FP32 SSM 检查点。可通过 `--mtp 3` 或 `--mtp 7` 临时覆盖 `speculative_config.num_speculative_tokens`。
- 使用 `enable_prefix_caching` 控制前缀缓存。上游根据该开关确定 Mamba 缓存模式。旧配置中的 `mamba_cache_mode` 可省略，保留时必须和开关一致，启动器不会将其传给 vLLM。每个对齐块至少要容纳全部草稿词元和一个目标词元。
- 默认使用 `FULL_DECODE_ONLY`。稠密模型启用异步调度，并在 `compilation_config.cudagraph_capture_sizes` 中显式列出图捕获规模。若要关闭图捕获，传入 `--eager` 或设置 `enforce_eager=true`。

<a id="split-pd"></a>

## 在单机上分离预填充和解码

先在昇腾环境中配置 Mooncake 传输组件，停止占用预填充设备或 1010 端口的融合服务。默认分离配置使用 `qwen3_5_mtp`、7 个草稿词元和延迟写回。两端都关闭前缀缓存。每批最多 16,384 个词元，预填充和解码的最大序列数分别为 64 和 32。

### 一次启动 P、D 和代理

```bash
bash scripts/install_serve.sh --pd-split --plan
bash scripts/install_serve.sh --pd-split
```

使用 `--config` 可指定另一份分离配置。启动器从同一份配置生成两端的参数和代理的后端地址。`--variant native`、`--model`、`--mtp`、`--eager` 和 `--additional-config` 同时作用于 P、D。`--plan` 可以在没有 NPU 或代理脚本的开发机上执行，不创建日志或启动进程。

- `host` 默认是 `127.0.0.1`，同时用于进程监听、代理转发、`IP_ADDRESS` 和 `HCCL_IF_IP`。将 `env.NETWORK_CARD_NAME` 改为本机网卡名后，启动器会同步设置 HCCL、Gloo 和 TP 通信网卡。
- `env` 保存两端共用的环境变量，`mooncake.prefill.env` 和 `mooncake.decode.env` 分别指定各自的覆盖值。启动器把 `custom_op_lib` 放在两端原有的 `LD_LIBRARY_PATH` 前面。三个子进程均清除大小写形式的 HTTP、HTTPS、FTP 和 ALL 代理变量，父终端环境保持不变。
- `proxy.script` 指向 vLLM-Ascend 的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`，使用启动器所在的 Python 解释器执行。若文件不存在，启动器会在启动两个后端前报错。客户端统一访问 `proxy.port`，默认值为 1010。
- 脚本在 `artifacts/logs/pd_split/<时间戳>_<短提交号>/` 下创建 `prefill.log`、`decode.log` 和 `proxy.log`。终端会打印三个路径并实时显示代理的标准输出和错误输出。预填充和解码服务的常规输出只写入各自的文件。可用 `--log-dir` 指定日志根目录。
- 使用 `--pd-split` 时，启动器在启动和运行期间持续监控三个服务。任一服务提前退出（包括退出码 0）、记录 `ERROR`、`CRITICAL`、`FATAL` 级别日志或打印 Python 异常栈，都会触发整组清理。即使后台线程报错后服务仍能接受请求，启动器也会停止部署并返回非零状态。
- 代理有时只在访问日志里记录请求失败。启动器会识别 Uvicorn 访问日志中 `POST /v1/completions` 和 `POST /v1/chat/completions` 的 HTTP 5xx 响应并停止整组服务。普通重试警告、健康检查返回的 503 和客户端请求返回的 4xx 本身不会触发停机。
- 出错时，终端会标明 `prefill`、`decode` 或 `proxy`，并给出对应日志路径和已知的退出码。P 或 D 的报错会附带日志片段。如果进程直接退出且未输出标准格式的错误，终端会显示该进程的日志末尾。完整日志仍保留在原文件中。
- 按 Ctrl+C 或向启动器发送 SIGTERM 也会停止本次启动的所有服务和工作进程。启动器向各服务进程组发送 SIGTERM，最多等待 3 秒，随后用 SIGKILL 清理残余进程。等待期间再次按 Ctrl+C 可跳过剩余等待。在支持子进程收养的 Linux 环境中，启动器还会回收另起会话的孤儿进程。

代理的 `/healthcheck` 只显示已登记的服务。请先[检查 P、D 是否就绪并通过代理发起请求](../README.md#pd-split)，再执行直接访问后端的冒烟测试。

### 只启动单个角色

接入外部路由器时，可在两个终端分别执行下面的命令。两端应使用相同的 Python 环境、模型权重、运行模式和配置文件。`--role` 与 `--pd-split` 互斥。使用原有 MoE 配置时，两条命令均追加 `--config configs/qwen36_35b_a3b.json`。

```bash
bash scripts/install_serve.sh --role prefill
bash scripts/install_serve.sh --role decode
```

| 配置 | 角色 | 物理 NPU 编号 | HTTP 端口 | Mooncake 端口 |
| --- | --- | --- | --- | --- |
| 稠密模型 TP2、DP1 | 预填充端（生产者） | 0、1 | 9510 | 53000–53002 |
| 稠密模型 TP2、DP1 | 解码端（消费者） | 2、3 | 8900 | 58010–58012 |
| MoE 模型 TP4、DP1 | 预填充端（生产者） | 0–3 | 8990 | 36000–36004 |
| MoE 模型 TP4、DP1 | 解码端（消费者） | 4–7 | 8991 | 37000–37004 |

`mooncake.prefill` 和 `mooncake.decode` 分别指定设备与端口，两端共用 TP、DP、MTP 深度和缓存设置。启动器根据 TP 和 DP 自动生成 `kv_connector_extra_config` 中的两端并行度。从各自的 `kv_port` 开始，为 TP × DP 个工作进程预留握手端口，再为 DP 个调度器预留端口。两组端口与三个 HTTP 端口不能重叠。稠密模型使用 NPU 缓冲区，P、D 的 `engine_id` 分别是 `"0"` 和 `"2"`。`MooncakeConnectorV2` 使用拉取模式，`use_layerwise` 默认为 `false`。

延迟写回时，Mooncake 需要传输卷积状态、FP32 检查点和包含待写回计数的回放页。原生 ReplaySSM 仅传输前两个分量。请确保两端使用相同模式、推测深度和并行度。

外部路由器或测试客户端先把提示词发给预填充端，请求中设置 `max_tokens=1` 和 `kv_transfer_params={"do_remote_decode":true}`。随后把相同的提示词、预填充端返回的 `kv_transfer_params` 和期望的生成长度发给解码端。只收到生成结果还不足以证明分离部署已生效，需核对两端的传输记录。

<a id="smoke"></a>

## 验证运行中的服务

在另一个终端使用装有 `requests` 和 `prometheus-client` 的 Python 运行冒烟测试。以下命令默认使用 `python3`，也可沿用启动服务时设置的 `REPLAYSSM_PYTHON`。测试前暂停其他请求，避免进程级计数器受到干扰。下面默认使用服务别名 `qwen3.8`，测试 MoE 模型时加上 `--model qwen3.6`。

稠密模型融合部署使用以下命令。测试 MoE 融合部署时改用 `--url http://127.0.0.1:8989 --model qwen3.6`。

```bash
"${REPLAYSSM_PYTHON:-python3}" tests/e2e/smoke.py --url http://127.0.0.1:1010
```

分离部署的冒烟测试直接访问 P 和 D，以便核对传输参数和计数器。测试 MoE 时将端口分别改为 8990 和 8991，并追加 `--model qwen3.6`。

```bash
"${REPLAYSSM_PYTHON:-python3}" tests/e2e/smoke.py --prefill-url http://127.0.0.1:9510 --url http://127.0.0.1:8900
```

客户端会检查服务是否就绪、模型别名是否匹配。默认合成提示词有 8,193 个词元。若要检查稠密模型分离部署时的分块预填充，可追加 `--prompt-tokens 32769`。客户端会比较首次请求与重复请求在贪心解码下输出的 16 个词元 ID。两种部署都要求推测草稿计数器增长。若上下文较短，可调整 `--prompt-tokens` 和 `--max-tokens`。

分离部署还会检查预填充端返回的块元数据，并确认它为解码端留出了最后一个提示词元。在发送任何本地对照请求之前，解码端的 `vllm:external_prefix_cache_hits_total` 和 `vllm:spec_decode_num_drafts_total` 都必须增长。随后客户端更换 `cache_salt`，让解码端在本地重新执行预填充，并逐个比较本地和远端生成的词元 ID。测试通过时输出 JSON，失败时以非零状态码退出。
