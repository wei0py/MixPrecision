# PR #44：4B TP2 全 BF16 Agent 基线

日期：2026-12-30。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的「任务 4 · 全 BF16 Agent 基线」和 [多卡部署计划](2026-12-30_mixkv-tp-graph.md)。本轮在 Qwen3.5-4B、两张 Ascend 910B4、TP=2 上跑通逐题计时、每轮上下文长度和 decode 批次统计；这是**本栈无沙箱回归基线**，不是最终独立留出集，也不是 Agent 验收通过。

## 提交与运行配置

| 项 | 值 |
| --- | --- |
| vLLM | `08bdd90`，未修改 |
| vLLM-Ascend | `goal/pr44-p1-tp2-graph` [`35d72ef`](https://github.com/wei0py/vllm-ascend/commit/35d72efe856f3fde3a4e8582e30390fe2aaf7330) |
| MixPrecision | 本报告分支 `goal/pr44-agent-baseline`（基于 PR #44 `2d5b06e`） |
| 模型 | Qwen3.5-4B，BF16 权重 |
| 设备 | 同机两张 910B4，`TP=2`、`PP=DP=PCP=DCP=1`，HCCL `world_size=2` |
| 服务 | `--dtype bfloat16 --kv-cache-dtype auto`，`FULL_DECODE_ONLY` 图，`--no-async-scheduling --no-enable-prefix-caching`，`--max-model-len 17408 --gpu-memory-utilization 0.5 --max-num-seqs 16` |
| MixKV | `enabled=true, graph_decode=true, trace=true`；所有请求 `kv_cache_precision=bf16`，即纯 BF16 路径 |
| 客户端 | 本地 24 题用新增的 [run_local_agent_baseline.py](../../dataset/harness/run_local_agent_baseline.py)；离线 28 题用既有 `run_offline_eval.py` 与 `run_pi_harness.py`，未修改评分规则 |

`trace=true` 仅用于同时记录每步 decode 批次和图回放；下面的串行耗时包含该观测开销，未另做 trace 关闭配对。

## 固定规则

- **任务与标签**：固定 `dataset/agent-baseline.jsonl` 24 个任务 ID，难度 `easy/medium/hard` 各 8 题，任务类型 `classify/context_lookup/reasoning/file_lookup` 各 6 题。不生成新题，不改期望答案。
- **模型设置**：`temperature=0`、`chat_template_kwargs={"enable_thinking": false}`、`max_tokens=128`，固定系统提示要求只输出答案并在文件题先调用 `read_file`。
- **工具**：只有 `file_lookup` 暴露一个本地 `read_file` 工具；首次模型返回工具调用后，在临时工作目录读取 `records.txt` 并把内容作为工具结果回传，工具题最多两轮模型调用，其余题一轮。工具结果只在本进程内读取固定 fixture，不是沙箱或真实容器工具。
- **重试规则**：每个模型请求在传输错误、超时、HTTP 429/5xx 或坏 JSON 时最多重试 1 次，等待 1 秒；不因答案错误重试。本轮没有发生重试，重试耗时路径未在实机触发。
- **评分**：完成数要求模型请求成功且返回非空答案；任务成功要求答案经 Unicode NFKC 去首尾空白后与期望精确匹配，文件题还要求 `read_file` 返回内容包含目标校验码。完成数与成功数分开统计。

## 本地 24 题串行基线

服务配置如上，客户端 `concurrency=1`，任务按数据集原顺序执行。逐题与逐轮记录在 [原始数据](raw/2026-12-30_pr44-agent-baseline.json)。

| 指标 | 结果 |
| --- | ---: |
| 完成 / 尝试 | 24 / 24 |
| 任务成功 / 尝试 | 15 / 24（62.5%） |
| 答案精确匹配 | 15 / 24 |
| 模型请求数 | 30 |
| 重试次数 | 0 |
| 端到端平均 | 0.3619 s |
| 端到端 P50 / P95 | 0.2602 s / 0.7463 s |
| 模型耗时合计（均值） | 8.6830 s（0.3618 s/题） |
| 工具耗时合计（6 个文件题） | 0.0021 s |
| 重试耗时合计 | 0.0000 s |
| 其余客户端开销合计 | 0.0005 s |
| 每轮上下文 tokens（prompt+completion）均值 / P50 / P95 / 最大 | 579.7 / 384 / 3363 / 3363 |

| 任务类型 | 完成 | 成功 | 端到端均值 | 说明 |
| --- | ---: | ---: | ---: | --- |
| `classify` | 6/6 | 5/6 | 0.1424 s | `classify-medium-2` 判错 |
| `context_lookup` | 6/6 | 0/6 | 0.4120 s | 都返回了正确工单号，但附带「节点 N…，工单 T…」说明，严格精确匹配失败 |
| `reasoning` | 6/6 | 4/6 | 0.1497 s | `reason-medium-2`、`reason-hard-2` 算术错误 |
| `file_lookup` | 6/6 | 6/6 | 0.7435 s | 6 题均调用 `read_file`，工具结果含目标校验码，两轮模型调用 |

| 难度 | 完成 | 成功 | 端到端均值 |
| --- | ---: | ---: | ---: |
| easy | 8/8 | 6/8 | 0.3505 s |
| medium | 8/8 | 4/8 | 0.3481 s |
| hard | 8/8 | 5/8 | 0.3871 s |

逐题上下文与耗时可在原始数据的 `local24_serial.results` 中按任务 ID 查看。文件题首轮 prompt 均为 358 tokens，工具结果回传后第二轮为 464/592/912 tokens（easy/medium/hard）；`context_lookup` 的 hard 题单轮 prompt 为 3346 tokens；其余任务单轮 prompt 为 91–354 tokens。

### 模型与非模型耗时

本轮非模型耗时只包含本地 `read_file` 文件读取（6 题合计约 2.1 ms）和客户端记账（约 0.5 ms），重试为 0；端到端时间几乎全部来自模型请求。真实容器/远端工具耗时不能由这个合成基线推断，后续接入沙箱或独立留出集时需要重新记录工具与重试分布。

## decode 批次与图形状

串行 24 题的 worker trace 共记录 308 个 decode 步，批次大小全部为 1，`graph_replayed=true` 为 308/308，回退 0。为观察多任务并发时的实际 decode 形状，用同一服务、同一 24 题另外跑了 `concurrency=4` 和 `concurrency=8` 探针（耗时含排队，不作为串行逐题基线）：

| 客户端并发 | 完成 / 成功 | 端到端均值 | decode 步批次直方图 | 图回放步 | 回退步（原因） |
| ---: | ---: | ---: | --- | ---: | --- |
| 1 | 24 / 15 | 0.3619 s | `{1: 308}` | 308 | 0（—） |
| 4 | 24 / 15 | 0.7769 s | `{1: 16, 2: 16, 3: 44, 4: 32}` | 81 | 27（`prefill`） |
| 8 | 24 / 15 | 0.9559 s | `{1: 14, 2: 7, 3: 3, 4: 8, 5: 7, 6: 7, 7: 14, 8: 8}` | 50 | 18（`prefill`） |

- 并发探针中观测到的纯 decode 批次为 1–8 条；当前 P1 捕获形状为 1/2/4/8/16 请求，覆盖已观测范围。批次 3/5/6/7 等非 2 次幂由 P1 的图选择/填充回放，trace 记为 `graph_replayed=true`；含 prefill 或混合格式的步按设计整批回退。
- 本地 24 题在 c8 下仍未观测到 16 条 decode 批次，因为答案通常只有 1–17 tokens；c16 形状来自此前 TP2 c16 吞吐对照的满批场景，保留用于服务容量和后续混批对照。
- 本地 24 题实际每轮上下文最大 3363 tokens，离线 28 题原始 prompt 最大 598 tokens，远小于 `max-model-len=17408`。本基线未覆盖 16k 长上下文 Agent 任务，图形状选择不把该范围当作已验证负载。

## 无沙箱 Harness 离线 28 题（全 BF16 回归）

同一服务、同一 BF16 路径、`concurrency=1`，四套离线集合计 28 题。它是既有回归子集，没有独立留出集所需的题量，也不是任务 6 的最终验收数据。

| 入口 | 完成 | 成功 | 分集 | 单请求/任务耗时均值 P50 / P95 |
| --- | ---: | ---: | --- | --- |
| 离线客户端 `run_offline_eval.py` | 28/28 | 21/28 | RULER 6/6、LongBench 6/6、BFCL 5/8、τ² Retail 4/8 | 0.3272 s：P50 0.3109 s / P95 0.4841 s |
| Pi Agent `run_pi_harness.py` | 28/28 | 23/28 | RULER 6/6、LongBench 6/6、BFCL 5/8、τ² Retail 6/8 | 1.0057 s：P50 0.9619 s / P95 1.1690 s（含 Pi 进程启动） |

离线 28 题的成功数与既有 2026-12-28 基线一致（21/28、23/28）。Pi 耗时包含 CLI 进程启动，不能和离线客户端单请求时间直接相减当作模型收益。

## 结论与限制

1. 本栈全 BF16 TP2 Agent 基线已建立：本地 24 题完成 24/24、成功 15/24，平均端到端 0.3619 s；离线客户端 28/28 完成、21/28 成功；Pi 28/28 完成、23/28 成功。后续低精度与 Harness 选档对照使用同一任务 ID、工具、重试规则和评分。
2. 逐题记录显示模型耗时占绝对主导，非模型工具与重试开销在本合成集上很小；`context_lookup` 的 0/6 是严格精确匹配下的输出格式失败，不是检索错页，后续策略对照不能只看得分不看输出格式。
3. 实际观察 decode 批次集中在 1–8 条，当前 1/2/4/8/16 图形状覆盖已观测负载；未观测到 16 条批次，也几乎没有真实长上下文或重试，不能据此推断长上下文与真实工具的延迟分布。
4. 本地 24 题使用新增固定规则 runner，未使用旧飞廉 JiuwenSwarm；归档的 9/24、21/24 不可回填或对比。离线与本地集都是无沙箱回归，最终验收仍需任务 4 与后端通过后的独立留出集。

## 复跑

```bash
# 服务（Qwen3.5-4B，TP=2，纯 BF16 图 + worker trace）
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 18100 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-async-scheduling --no-enable-prefix-caching \
  --tensor-parallel-size 2 --max-model-len 17408 \
  --gpu-memory-utilization 0.5 --max-num-seqs 16 \
  --additional-config '{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":false,"fuse_decode_kv":false,"fuse_decode_kv_write":false,"verify_fused_decode_kv":false,"trace":true,"graph_decode":true}}'

# 本地 24 题串行基线（trace 日志用于 decode 批次统计）
python dataset/harness/run_local_agent_baseline.py \
  --dataset dataset/agent-baseline.jsonl --model "$MODEL_DIR" \
  --base-url http://127.0.0.1:18100 --concurrency 1 \
  --trace-log /path/to/server.log --output /tmp/local24-bf16.json

# 离线 28 题（逐集合运行；精度固定 bf16）
python dataset/harness/run_offline_eval.py \
  --dataset dataset/harness/ruler-niah.jsonl --base-url http://127.0.0.1:18100 \
  --model "$MODEL_DIR" --send-precision --precision-override bf16 \
  --output /tmp/offline-ruler-niah.json
```

原始数据：[2026-12-30_pr44-agent-baseline.json](raw/2026-12-30_pr44-agent-baseline.json)。
