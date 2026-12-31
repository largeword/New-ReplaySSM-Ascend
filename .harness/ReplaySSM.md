# ReplaySSM 按请求写回状态

本项目采用 Ascend-Harness 提交 `5105f08` 中的补充检查。工作流状态和验收标准由 CannBot 管理。当前安装清单在 `.codex/cannbot-plugin.json`，智能体定义在 `.codex/agents`，技能在 `.agents/skills`，工作流文件在 `.cannbot/plugins`。

## 基线与参考代码

以 `reference/replayssm-flush-buffer-ysm` 的提交 `190368cd3` 作为只读参考。本次适配以 vLLM-Ascend `main` 提交 `46cf39f63` 和该提交 A3 镜像指定的 vLLM `v0.36.0`（`770a0d5ea`）为唯一验证基线。后续按[手动更新流程](../README.md#手动更新开发基线)同步。真机运行只检查所需接口。使用默认配置分别启动新进程，对比 `--variant candidate` 的延迟写回与 `--variant native` 的原生 ReplaySSM。原生模式保留 `use_replayssm` 设置。该字段关闭或缺失时验证原生 vLLM 不带 `--use-replayssm`。操作步骤见[启动说明](../README.md#a3-serve)和[部署指南](../docs/serving.md)。

验证免安装启动时，`tests/unit/test_source_bootstrap.py` 使用没有 pip 和项目安装记录的临时环境，检查主进程、模拟 EngineCore 和两个工作进程在首次导入 vLLM 时的 Hook 状态。融合、预填充和解码都要覆盖 `candidate` 与 `native` 两种模式。

验证已安装过插件的环境时，绕过本项目的启动器，按[原生 ReplaySSM 启动说明](../README.md#upstream-replayssm)使用上游命令。`tests/unit/test_original_replayssm.py` 在独立进程中检查插件自动发现、原生命令行解析、平台校验和缓存布局。

每次运行记录实际加载的 vLLM 和插件路径、代码版本、CANN、驱动、芯片型号、模型、张量并行度、图模式和推测深度。

下表中的路径均相对于独立插件目录 `replayssm_ascend/`。

| 文件 | 需要验证的行为 |
| --- | --- |
| `layout.py` | 第三个缓存分量存放对齐的 FP32 记录和分组查询注意力共享的键。图回放期间保持分配和地址稳定。 |
| `kernels/gdn/gdn_recoverssm_verify.py` | 验证候选词元前先回放已接受但尚未写回的记录，排除被拒绝的后缀。 |
| `kernels/mamba/prepare_commit_plan.py` | 读取参考层的待写回步数。遇到块边界或目标页变化时强制写回，压缩后的任务列表排除非活动行。 |
| `kernels/gdn/gdn_recoverssm_commit.py` 和 `kernels/mamba/compact_conv_state.py` | 只写回选中行的检查点，保证各层计数一致，每轮更新卷积历史。 |
| `worker/precopy.py` 和 `kernels/mamba/precopy.py` | 对齐复制时保留尚未写回的前缀。检查混合预填充、页面复用、前缀导出和整页写时复制。 |

## 每个请求的写回规则

设推测深度为 D，已接受但尚未写回的步数为 P，本轮接受的步数为 A（含目标词元）。验证时尚不知道 A，需要预留 P + D + 1 个位置。每页容量为 2D，因此 P ≤ D − 1。满足 P + A ≥ D、到达对齐边界或切换目标状态页时写回。活动请求即使没有接受任何草稿，也会接受目标词元。填充行和非活动行不提交。计划生成和任务压缩都在设备上完成。

## 验证与性能分析

真机从仓库源码启动，无需安装本项目。启动、冒烟测试和性能测量直接使用昇腾环境自带的 Python。启动脚本优先使用 `REPLAYSSM_PYTHON`，未指定时依次查找 `python3` 和 `python`。以下检查在本地开发环境中执行。

```bash
uv run --locked python .harness/check_replay.py
bash scripts/test_cpu.sh
```

第一条命令检查页面布局和逐请求规则。更新主线后需核对 GDN 门控归一化只执行一次、图填充行保持不变、第二版模型运行器的预拷贝保留待写回前缀、Mooncake 注册和传输完整的三个缓存分量。第二条命令还运行单元测试与 Triton 解释器测试。编译后的数值校验见 [CANN 功能仿真](../docs/simulation.md)。真机需进一步检查前缀复用、图回放、分离部署时的缓存传输和相同输入下的输出词元编号。

使用 `model-infer-optimize` 分析模型基线、图模式和缓存行为，使用 `triton-op-generator` 检查现有内核。单独评估 TileLang 移植时使用 `tilelang-op-orchestrator`，分析算子瓶颈时使用 `ops-perf-optimize`。

[性能对比](../docs/performance.md)应固定输入、接受序列和批大小，记录写回比例、待写回步数分布、检查点读写量、验证和提交耗时、端到端解码吞吐量、尾延迟，以及预热和同步方式。将原始结果及失败记录关联到当前工作流。可参考[图状态](skills/ascend-graph-state/SKILL.md)、[精度约定](skills/ascend-precision-contract/SKILL.md)和[性能实验](skills/ascend-performance-experiment/SKILL.md)的补充检查。

## 恢复本地开发工具

在项目根目录执行 `git submodule update --init --jobs 4`，将 `reference/` 下的四个子模块检出到[指定提交](../README.md#源码来源)。Git 忽略自动生成的依赖和本机专用的 Codex 链接。安装 CannBot 的 `install-helper` 并缓存所需仓库后，从项目根目录执行以下命令。

```bash
install-helper install model-infer-optimize triton-op-generator tilelang-op-orchestrator ops-perf-optimize ops-simulator ops-profiling ops-theoretical-performance-estimation --tool codex --level project --offline --yes
uv run --locked python reference/Ascend-Harness/tools/install.py .
```

第二条命令预览差异。确认没有文件冲突后，可追加 `--apply` 补齐缺失文件。CannBot 即使在离线模式下也可能拉取依赖。初始工作流版本为 `model-infer-optimize 1.1.0`、`triton-op-generator 1.0.0`、`tilelang-op-orchestrator 1.2.0` 和 `ops-perf-optimize 4.1.0`。重新安装后请核对生成的清单。
