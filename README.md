# 用 AISBench 压测已运行的 vLLM 服务

在服务之外的另一个终端运行 [aisbench_test.py](aisbench_test.py)。可以固定客户端并发测一轮，也可以给出首词元时延（TTFT）和后续每个输出词元时延（TPOT）的上限，搜索两项都达标的最大实测运行批量。默认测 PD 融合。

## 快速开始

已有服务端工作树时，可从服务端仓库根目录执行以下命令，为压测分支建立独立工作树。已有压测工作树时直接进入该目录。

```bash
git fetch origin
git worktree add ../new_replayssm_ascend-aisbench aisbench
cd ../new_replayssm_ascend-aisbench
git submodule update --init reference/aisbench_auto_tools_prefix
```

若本地只有远端跟踪分支，也可用 `git worktree add -b aisbench ../new_replayssm_ascend-aisbench origin/aisbench`。

保留第一个终端中的 vLLM 服务。第二个终端进入 `aisbench` 分支的工作目录，使用已装好 AISBench 的 `python3`。客户端需能读取模型的分词器，访问服务的 `/v1/models`、`/v1/chat/completions` 和后端的 `/metrics`。测试前请暂停其他流量。

默认服务为 `127.0.0.1:1010`，模型名为 `qwen3.8`，分词器目录为 `/mnt/share/weight/Qwen3.8-27B`。按需修改 [config.py](config.py) 中的 `HOST_IP`、`HOST_PORT`、`MODEL_NAME` 和 `MODEL_PATH`。

### 固定并发

以下命令以 16 并发发送 64 条正式请求，再重复一轮。

```bash
python3 aisbench_test.py --concurrency 16 --data_num 64 \
  --input_len 8192 --output_len 1024 --repeat 2
```

### 搜索最大达标批量

以下命令要求 TTFT 的 P99 不超过 1000 毫秒，TPOT 的平均值不超过 30 毫秒。

```bash
python3 aisbench_test.py --ttft-ms 1000 --tpot-ms 30 \
  --ttft-stat P99 --tpot-stat Average --max-batch-size 64
```

### PD 分离

请求经代理发往预填充和解码服务。默认代理端口为 1010，Prefill 指标端口为 9510，Decode 指标端口为 8900。

```bash
python3 aisbench_test.py --pd-split --ttft-ms 1000 --tpot-ms 30 \
  --prefill-host 127.0.0.1 --prefill-port 9510 \
  --decode-host 127.0.0.1 --decode-port 8900
```

项目默认分离配置关闭了前缀缓存。要测共享前缀的实际复用收益，请确认服务端已启用前缀缓存。脚本只读取服务指标，不会改变服务配置。

### 选择运行模式

仅设置 `concurrency` 时运行固定并发。设置 `ttft_ms` 和 `tpot_ms` 后进入搜索模式，此时 `concurrency` 指定首轮并发和搜索上限，`--repeat` 仅用于固定并发。把常用值写入 `config.py` 的 `Settings` 后可以直接执行 `python3 aisbench_test.py`。查看全部选项请运行 `python3 aisbench_test.py --help`，参数名支持连字符和下划线两种写法。

### 复用服务配置

命令行参数优先，其次是 `--config` 指定的服务 JSON，最后是 `config.py`。可以单独检出压测分支，服务端仓库只在需要读取其 JSON 时才用到。

```bash
python3 aisbench_test.py --config ../new_replayssm_ascend/configs/target.json \
  --concurrency 16 --npu_num 2

python3 aisbench_test.py --config ../new_replayssm_ascend/configs/target_pd_split.json \
  --ttft-ms 1000 --tpot-ms 30
```

含 `proxy` 的 JSON 自动选择分离模式。`--host-ip`、`--host-port` 可改请求入口，`--url` 可直接指定服务根地址。`--model-name` 和 `--path` 分别覆盖服务模型名和客户端分词器目录。需要鉴权时使用环境变量 `AISBENCH_API_KEY`。分离部署的后端指标地址和 `POD_INFO` 节点需允许压测端直接读取，脚本不会向这些地址转发代理密钥。

## 数据与预热

| 数据来源 | 选择方式 | 未指定 `--data_num` 时每轮正式请求数 |
| --- | --- | --- |
| AISBench 合成数据 | 默认 `--dataset_type synthetic` | 本轮客户端并发 × 4 |
| 自动生成的 GSM8K | `--dataset_type normal` 或 `prefix_cache` | 并发上限 × 4，所有档位复用同一份数据 |
| 外部 JSONL | `--dataset /path/to/full.jsonl` | 全部有效行，每行的 `question` 必须是非空字符串 |

沿用原工具命令时，`--dataset none` 和 `--dataset_prefix none` 等同于省略对应参数。省略 `--dataset_type` 时默认使用合成数据，显式指定 `normal` 或 `prefix_cache` 时自动生成 GSM8K 数据。若使用外部正式数据并开启 `--prefix_test`，请用 `--dataset_prefix` 指定实际的预热文件。

`--data_num` 与 `--num-prompts` 等价，指定时必须覆盖并发上限。输入和输出默认分别为 8192 和 1024 个词元。合成数据的 `--prefix-len` 默认 0，计入输入长度。实际词元数以 AISBench 原生报告为准。脚本仅做流式压测，支持 `--test_type stream`。模型支持思考模式时可加 `--enable_think`。固定并发可用 `--output_len 1` 测首词元，此时 TPOT 无法计算。搜索至少需要两个输出词元。

固定并发和自动搜索**默认不预热**，直接发送正式请求。加 `--num-warmups 1` 后每轮先发 1 条。仅设置 `--warmup-mode` 不会增加请求数。启用普通预热后，默认的 `isolated` 模式使用不同的 `cache_salt` 隔离预热和正式请求。`--warmup-mode native` 沿用 AISBench 原生预热，部分正式请求可能复用缓存。原生预热与正式请求在同一进程运行，缓存计数包含两者，运行峰值仍仅取正式窗口。

### 测量 GSM8K 共享前缀

若尚未初始化子模块，在压测目录检出 [语料与生成工具](reference/aisbench_auto_tools_prefix)。

```bash
git submodule update --init reference/aisbench_auto_tools_prefix
```

以下示例构造 4 个公共前缀，每条请求的目标共享比例为 50%。`--prefix_test` 先用前缀数据预热，再发送完整请求，取代普通预热。预热阶段默认每条只生成一个词元。同一轮预热和正式请求使用相同的 `cache_salt`，复测和不同档位会换用新值。

```bash
python3 aisbench_test.py --dataset_type prefix_cache \
  --input_len 8192 --output_len 1024 --concurrency 16 --data_num 64 \
  --prefix_num 4 --repeat_rate 50% --prefix_test --dp 1
```

使用已有的完整数据和前缀数据时，可按以下方式启动搜索。

```bash
python3 aisbench_test.py --dataset_type prefix_cache --prefix_test \
  --dataset /path/to/full.jsonl --dataset_prefix /path/to/prefix.jsonl \
  --repeat_rate 0.5 --ttft-ms 1000 --tpot-ms 30
```

- `--dp` 指定数据并行规模，`--warmup_output_len` 设为 0 时沿用正式输出长度。`--repeat_rate` 可以写作 `50%` 或 `0.5`，实际命中率取决于调度、缓存和路由。
- `--seed` 默认为 1。定长、单前缀、100% 共享时可以使用 `--prefix_seed 42` 固定前缀。需要交替反转各组请求的顺序时可加 `--reverse_dataset`。自动生成前缀会在 `DATASET_PATH` 记录已用语料。确认可以重新使用旧语料时加 `--reset_corpus`。
- 自动生成的 GSM8K 支持 `--length_min` 和 `--length_max` 指定范围，或 `--length_mean` 和 `--length_std` 指定高斯分布。也可单独指定 `--length_mix '4k:60:0.25,8k:40:0.5'`，表示 60% 请求长度为 4096、共享 25%，其余长度为 8192、共享 50%。默认各档独立生成前缀，`--prefix_mode shared` 让各档复用前缀池。

## 搜索与结果

- 时延采用 AISBench 全程 `total` 统计。两项独立选择 `Average`（默认）、`Min`、`Max`、`Median`、`P75`、`P90`、`P99`。两项均不超过上限、正式请求全部成功且测量有效才算达标。
- 默认 `--search binary` 假设时延随并发大致单调。先测 `--concurrency` 指定的上限，超限就逐次减半，奇数向下取整，最低测到 `--min-batch-size`。找到达标档后，在该档与上一档之间二分查找并复测临界档。例如上限为 32，若 32、16 超限，8 达标，下一档就测 12。若 32 首测和复测都达标，搜索到此结束。
- `--search full` 从上限逐档降到下限，适合时延波动较大的服务。两种模式都要求候选档两轮达标，报告两轮较高的运行峰值。上限达标时可调高 `--concurrency` 继续测。
- `--min-batch-size` 默认 1，默认上限为融合 64、分离 32，读取服务 JSON 时取融合或 Decode 的 `max_num_seqs`。`--request_rate` 默认 0，发送速率不限。`--cooldown` 默认 5 秒。
- `Client BS` 是客户端的最大在途请求数。`Running` 取正式请求窗口内 `vllm:num_requests_running` 的采样峰值，同一时刻各引擎求和。`Waiting` 单列排队峰值。融合运行数包含预填充和解码，分离以 Decode 峰值排名，同时列出 Prefill 峰值。采样间隔默认 100 毫秒，短时峰值可能落在两个样本之间。若提示缺少有效运行样本，可减小 `--interval-ms` 或增加请求数。
- 前缀命中率按阶段前后的计数器差值计算。每个节点按引擎分别计算本地 HBM 和外部缓存的命中与查询词元数，再按角色汇总。`POD_INFO` 可配置多个 `主机:端口`，覆盖融合或 Prefill 的缓存统计地址。`N/A` 表示缺少有效数据、计数器重置或没有查询。

### 复测和提前停止

首轮按该档配置的请求数跑完，超限的并发直接淘汰。搜索会复测可能入选的达标档，避免一次偶然的低时延决定结果。获选需要两轮都达标。固定并发的 `--repeat` 始终执行完整轮次。

默认只在**复测已经不可能达标**时提前停止。脚本从 AISBench 本地临时文件读取已完成的正式请求，把其余请求的时延全部按零计算。如果 TTFT 或 TPOT 选定统计列的全程下界仍高于上限，就停止本轮客户端并继续搜索，vLLM 服务保持运行。比如计划复测 120 条，平均 TPOT 上限为 15 毫秒，前 80 条平均 24 毫秒，即使后 40 条时延全为零，最终平均值仍至少为 16 毫秒。

- 临时明细不可用或格式不兼容时，等待原生报告。`--no-early-stop` 可关闭复测中的提前停止。首轮超限的档位仍只测一次。
- 提前停止时，`summary.json` 和 `summary.csv` 会标记 `early_stopped` 并记录已读请求数 `completed_requests`、计划请求数 `requests`、超限指标和时延下界。已发出但尚未写入明细的请求不计入已读条数。该轮保留日志和采样文件，完整时延、运行峰值和原生报告路径留空，`aisbench_result.csv` 只收录跑完的轮次。
- 早停检查只读本地文件。若取消后还有在途请求，下一档启动前最多额外等 5 秒，确认后端空闲后再测。

### 可选的快速复测

加 `--quick-confirm` 可以缩短首轮明显达标的复测。仅适用于无公共前缀的合成数据，要求两项均选择 `Average`，且首轮两项都不超过各自上限的 90%。其余情况保持完整复测。复测取首轮请求数的一半（向上取整）、并发的两倍和普通预热数三者的最大值，最多取首轮请求数。

```bash
python3 aisbench_test.py --dataset none --input_len 3072 --output_len 100 \
  --data_num 120 --concurrency 32 --request_rate 0 \
  --ttft-ms 1000 --tpot-ms 15 --quick-confirm
```

例如并发 32 时，首轮发送 120 条。若平均 TTFT 不超过 900 毫秒且平均 TPOT 不超过 13.5 毫秒，复测计划发送 64 条。终端和汇总文件会标出快速复测，原生报告按实际请求数统计。缩短复测会减少样本，可能漏掉偶发慢请求。需要同样样本量时保留默认设置。

### 终端和日志

交互终端实时显示 AISBench 原生日志、动态进度条和结果表。标准输出重定向到文件或管道时保留普通日志和表格，去掉进度条刷新和光标控制字符。分轮日志和合并日志保留原始输出，密钥会被遮盖。

结果位于 `artifacts/pd_fusion/` 或 `artifacts/pd_split/` 下按时间戳和压测提交编号命名的目录，`--work-dir` 可更换根目录。按 Ctrl+C 只停止压测，保留正在运行的服务和已有结果。

| 文件 | 内容 |
| --- | --- |
| `aisbench_result.csv` | 每个完整轮次一行，保留原工具列名。`--npu_num` 用于把总吞吐折算为单卡吞吐，默认 1 |
| `aisbench.log`、`aisbench_all.log` | 最近阶段日志及本次所有阶段的合并日志 |
| `config.json`、`summary.json`、`summary.csv` | 生效配置、各轮统计和搜索结果。`max_running_batch_size` 是最大实测运行峰值，`client_batch_size` 是对应的客户端并发 |
| `bs_<并发>_run_<轮次>/` | 采样明细 `metrics.jsonl`、原生报告和请求明细。各阶段的 `cache.json` 记录缓存统计 |

## 开发验证

```bash
uv run --locked python -m pytest -n 16 -q
uv run --locked ruff check aisbench_test.py config.py benchmark tests
```

在已安装 AISBench 的环境中，用本地模拟服务和临时分词器验证端到端流程。冒烟脚本的 `--warmup-mode` 测试用例会显式启用 1 条预热。`--gsm8k` 和 `--fixed` 可分别与 `--pd-split` 组合。

```bash
python3 tests/native_smoke.py
python3 tests/native_smoke.py --pd-split
python3 tests/native_smoke.py --warmup-mode isolated
python3 tests/native_smoke.py --pd-split --warmup-mode native
python3 tests/native_smoke.py --gsm8k
python3 tests/native_smoke.py --fixed
python3 tests/native_smoke.py --early-stop
python3 tests/native_smoke.py --pd-split --early-stop
python3 tests/native_smoke.py --quick-confirm
```
