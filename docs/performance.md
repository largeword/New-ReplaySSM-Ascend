# ReplaySSM 性能验证

每次对比都要固定模型、推测深度、并行配置和部署方式。分别用新进程运行 `native` 和 `candidate`。保存客户端结果时，一并记录服务端启动配置、插件路径、代码版本、硬件型号、CANN 和驱动版本。客户端只能说明请求使用了哪些配置，实际加载的版本和参数以服务端日志为准。

服务对比使用上游 ReplaySSM 作为基线。`native` 保留配置中的 `use_replayssm=true`，直接运行上游 `vllm serve --use-replayssm`，沿用 vLLM 的插件和缓存环境。`candidate` 启用项目的延迟写回插件。请核对实际计算和缓存精度、图捕获规模及预热情况，避免将所有性能差异都归因于写回次数。

内核基准 `benchmarks.kernels` 使用本地内核每轮写回检查点，作为两种延迟写回内核的对照。该基准不启动 vLLM 服务，内核耗时与上游服务的端到端耗时应分别报告。

## 在 CPU 上复现检查点写回次数

```bash
uv run --locked python -m benchmarks.kernels --cpu-check --model qwen38_27b --mtp 7 --trace mixed
```

CPU 测试使用缩小的张量和 Triton 解释器，以每轮写回的结果为基准，比较推测验证输出和重建后的最终状态。两种延迟写回实现使用同一套写回决策。其中一种只遍历需要写回的请求列表，另一种遍历全部请求。

每组测试包含 2 个请求，每个请求执行 4 轮，因此共有 8 次写回机会。两个模型的键头数与值头数比例不同，但测得的写回次数相同。两种推测深度、两个模型和三种接受模式共 12 组测试全部通过，两种延迟写回实现的计数一致。

| 接受模式 | 每轮写回 | 延迟写回 MTP3 | 延迟写回 MTP7 |
| --- | ---: | ---: | ---: |
| `short`，只接受目标词元 | 8 | 2 | 0 |
| `mixed`，每轮接受长度变化 | 8 | 6 | 3 |
| `full`，接受全部草稿词元 | 8 | 8 | 8 |

表中只统计测试期间的逻辑写回次数。以 MTP7 的 `short` 为例，4 轮结束后每个请求还有 4 步待写回。最终校验通过只读方式重建状态，后续遇到对齐块边界或切换目标页仍可能触发写回。CPU 测试没有测量设备耗时和实际显存流量，不能根据写回次数直接推算加速比。

## 在 A3 真机上测量内核性能

按 [A3 环境说明](../README.md#a3-serve) 配置 CANN 和 `REPLAYSSM_PYTHON`，选择空闲设备。基准脚本只在真机上计时，拒绝使用 Triton 解释器或 CANN 功能仿真器测量性能。`--tp` 决定一个并行进程上的张量形状，脚本只在一张卡上测量单层 GDN。稠密模型默认用 TP2，每卡有 8 个键头、24 个值头。复测原 TP4 形状时指定 `--tp 4`。MoE 模型默认用 TP4，每卡有 4 个键头、8 个值头。

```bash
"${REPLAYSSM_PYTHON:-python3}" -m benchmarks.kernels \
    --model qwen38_27b --tp 2 --mtp 7 --trace mixed --batch 16 --steps 16 \
    --warmup 2 --repeats 10 --output artifacts/a3/dense-tp2-mtp7-mixed.json
```

脚本在计时前准备固定的接受序列，核对输出和状态，再对每种实现预热。第一轮测量在每次执行完整序列前后同步设备，第二轮通过设备事件分别测量验证和提交耗时。提交耗时包括写回决策和卷积历史更新。

测试 MoE 时改用 `--model qwen36_35b_a3b --tp 4`。对两个模型分别复测 MTP3、MTP7 和表中三种接受模式。为各组结果设置不同的 `--output` 路径。比较同步后的每步耗时中位数、各阶段设备耗时、待写回步数分布和逻辑读写量。尤其要检查全部接受草稿的情况，此时请求列表压缩无法减少写回次数，需确认是否引入额外开销。

如需分析时间线，用 CANN 的 `msprof` 单独采集并保存原始记录。服务延迟和吞吐量应以关闭性能采集后的测量结果为准。

```bash
msprof --output="$PWD/artifacts/a3/profile" \
    "${REPLAYSSM_PYTHON:-python3}" -m benchmarks.kernels --model qwen38_27b --tp 2 --mtp 7 --trace mixed
```

正式对比算子性能时，项目的 CannBot `ops-profiling` 工作流提供应用级计时方法。它连续执行 10 组预热和目标测量。该方法的统计口径与上述完整序列的实际耗时及设备事件耗时不同，应分开报告。

<a id="service"></a>

## 对比服务性能

两次测量共用一份 `use_replayssm=true` 且 `additional_config.replayssm_config.defer_flush=true` 的配置。分别用 `--variant native` 和 `--variant candidate` 启动服务。建议先加 `--plan`，确认两次的 `vllm_argv` 都包含 `--use-replayssm`，再看 `variant` 和 `config` 确认只有 `candidate` 启用了延迟写回。两种模式的 `vllm_argv` 都会省略项目专用的 `replayssm_config`。若总开关关闭或缺失，`native` 会省略 `--use-replayssm`。若任一开关关闭或缺失，指定 `--variant candidate` 也只会启动 `native`，此时无法对比两种实现。

默认配置会加载 `/mnt/share/weight/Qwen3.8-27B`，使用 0、1 号卡和端口 1010。该配置允许执行模型代码并读取根目录下的本地媒体。请在可信环境中运行，尤其要检查 `native` 的实际监听地址和访问范围。具体设置见[部署说明](serving.md#预览启动配置)。

每次启动后先用[冒烟测试](serving.md#smoke)确认服务工作正常，再暂停其他请求。将下面的 `variant` 设为本次实际运行模式。`--config`、`--model`、`--mtp` 和 `--eager` 应与启动参数一致。融合部署默认读取 [configs/target.json](../configs/target.json)。

```bash
variant=candidate
"${REPLAYSSM_PYTHON:-python3}" -m benchmarks.service --variant "$variant" \
    --mtp 7 \
    --requests 32 --concurrency 4 --prompt-tokens 8193 --output-tokens 128 \
    --output "artifacts/service/dense7-fused/$variant.json"
```

[PD 分离部署](serving.md#split-pd)使用 `--pd-split`，兼容原有的 `--split`。客户端默认读取 [configs/target_pd_split.json](../configs/target_pd_split.json)，直接请求预填充端（9510），再将 `kv_transfer_params` 转交解码端（8900）。计时包括两次请求和 Mooncake 拉取，不包含 1010 端口的代理开销。跨机测量时可用 `--prefill-url` 和 `--url` 分别指定预填充端及解码端地址。

```bash
variant=candidate
"${REPLAYSSM_PYTHON:-python3}" -m benchmarks.service --pd-split --variant "$variant" \
    --mtp 7 --requests 32 --concurrency 4 --prompt-tokens 8193 --output-tokens 128 \
    --output "artifacts/service/dense7-split/$variant.json"
```

分离配置的两端均使用 TP2、MTP7，关闭本地前缀缓存。解码端的远端命中计数器仍会记录通过 Mooncake 拉取的词元数。两端每批最多处理 16,384 个词元。若需覆盖分块预填充，可用 `--prompt-tokens 32769`，为解码端保留最后一个词元后，预填充端处理其余 32,768 个词元。

收集到同一种部署方式的两份结果后，在 Bash 中运行对比命令。分离部署将路径中的 `dense7-fused` 改为 `dense7-split`。

```bash
"${REPLAYSSM_PYTHON:-python3}" -m benchmarks.service --compare \
    artifacts/service/dense7-fused/{native,candidate}.json
```

每个并发客户端先发送一次不计时的预热请求。正式测量使用固定随机种子生成提示词序列，每个请求都设置新的 `cache_salt`，采用固定输出长度的贪心解码。分离部署从发送预填充请求前开始计时。客户端检查推测草稿计数器是否增长，分离部署还会检查远端缓存命中数。

脚本根据实际经过的时间计算输出吞吐量，并记录每个请求的首词元延迟、平均每个后续词元耗时和端到端延迟。平均每个后续词元耗时等于首个与末个流式词元之间的时间差除以输出词元数减一。一次流式事件可能包含多个词元。

对比脚本会拒绝工作负载不同的结果，并报告 `candidate` 相对 `native` 的吞吐量比值，以及输出词元 ID 摘要不一致的请求数。若输出有差异，应先排查原因再评估性能。请按模型、MTP 深度、图模式和部署方式分别保存结果，在空闲设备上重复测量以评估波动。
