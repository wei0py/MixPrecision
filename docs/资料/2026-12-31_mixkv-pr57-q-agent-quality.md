# 57-Q Agent 质量修复、逐轮精度取证与独立留出集

日期：2026-12-31。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的 57-Q 任务：修复两端工具调用配置与 runner 逐轮精度/实际执行回传，先验真实工具调用，复跑本地 24 题并独立检查 `context_lookup`，准备并运行隔离的独立留出集。分支 `goal/pr57-q` 基于 PR #44 分支 `bc08d1c`，不修改 service 后端代码。

## 1. 配置与 runner 改动

- **服务端工具调用**：B0 与 I2 服务启动均增加 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`（Qwen3.5-4B chat template 为 XML `<tool_call><function=...>` 格式）。其余沿用 4B 固定配置：`--tensor-parallel-size 1 --max-model-len 17408 --max-num-seqs 32 --gpu-memory-utilization 0.75 --dtype bfloat16 --kv-cache-dtype auto`，`--trace` 打开用于逐请求执行取证（因此本轮端到端时间带 trace 开销，不作性能结论）。
- **runner 精度参数**：`dataset/harness/run_local_agent_baseline.py` 新增 `--kv-cache-precision {native,bf16,int8}`，默认 `native`。`native` 不发送 `vllm_xargs`（B0）；I2 使用 `--kv-cache-precision int8`，每轮 payload 发送 `vllm_xargs.kv_cache_precision=int8`；逐轮结果记录 `kv_cache_precision_sent`。
- **按请求回查实际执行**：扩展 `--trace-log` 解析，用响应 `request_id` 前缀匹配 worker `mixed_kv_forward` 内部请求 ID，逐轮汇总 `trace_matched`、prefill/decode 记录数、实际 `formats`、`executed_formats`、graph replay/fallback 原因、native decode 层数、FIA 次数与历史 gather。评分、轮数上限和重试规则保持不变。
- 初始失败与修复后结果分开保存：旧 raw 中 local24 两端各 6 题工具 HTTP 400 保留在 `docs/资料/raw/2026-12-30_pr44-fixed-int8-4b/`；本轮修复后结果与证据在新目录。

## 2. 工具调用探针（先验一条真实工具请求）

用修复后的服务端与 runner 对 `file-easy-1` 做单题探针（I2，`--kv-cache-precision int8`）：

- 完成 `completed=true`，`task_success=true`，答案 `C864907` 与期望一致；共 2 轮：第 1 轮 `finish_reason=tool_calls`、`tool_call_count=1` 调起 `read_file`，第 2 轮最终回答 `C864907`。
- 两轮请求 ID 均被 trace 匹配（2/2）；实际 `formats` 与 `executed_formats` 均为 `int8`，共 32 条 decode 记录全部 `graph_replayed=true`，fallback 0，8 层 native decode、8 次 FIA、无历史 gather、direct coverage 1.0。
- 证据：[探针结果摘要](raw/2026-12-31_pr57-q/execution-trace-summary.json)与原始运行日志字段 `kv_cache_precision_sent=int8`。

## 3. 本地 24 题复跑（修复后）

两端均为 24/24 完成、0 重试；B0 与 I2 均为 **15/24 成功（62.5%）**，逐题双向翻转：lost 0、gained 0。

| 任务类型 | B0 完成/成功 | I2 完成/成功 | 说明 |
| --- | ---: | ---: | --- |
| classify | 6 / 5 | 6 / 5 | 逐题一致 |
| context_lookup | 6 / 0 | 6 / 0 | 见第 4 节独立检查 |
| file_lookup | 6 / 6 | 6 / 6 | 修复工具配置后全部完成两轮并答对 |
| reasoning | 6 / 4 | 6 / 4 | 逐题一致 |

汇总：B0 平均端到端 0.3608 s、工具耗时合计 2.682 ms；I2 平均 0.3961 s、工具耗时合计 2.098 ms（open trace 下耗时仅作记录，不作速度比较）。compare 的 `lower95pp` 为 −11.735 pp，仅说明 24 题样本不足以承担独立留出验收，不当作质量等价结论。

**逐轮精度与执行回查：** B0 30 轮全部 `kv_cache_precision_sent=None`，trace 中无 `mixed_kv_forward` 记录（原生 BF16 路径、MixKV 关闭，与启动配置一致）；I2 30/30 轮均有 trace 且全部发送 `int8`，实际 `actual_kv_formats=['int8']`、`executed_formats=['int8']`，decode graph replay 308/308、fallback 0、最大 native decode 8 层、最大 FIA 8 次、历史 gather 0。证据：[执行回传摘要](raw/2026-12-31_pr57-q/execution-trace-summary.json)。

## 4. `context_lookup` 0/6 独立检查

逐题检查输入、期望答案和实际输出（记录在 [context-audit.json](raw/2026-12-31_pr57-q/context-audit.json)）：

- 6 题的 prompt 都包含目标节点与期望工单号，期望答案 `Txxxxxx` 确实在 prompt 中；
- prompt 只说“只输出答案，不要加解释或格式”，没有说明只要工单号；B0 与 I2 都输出完整记录行（例如 `节点 N2987，工单 T967183`），该输出包含期望 `T967183`，但原评分器按 NFKC 去空白后精确匹配 `T967183`，因此 `answer_match=false`；
- 两端输出完全一致，0/6 是**任务提示与精确评分口径不一致**，不是精度路径或工具调用故障。本轮按任务要求保持原评分规则，不改数据集/评分器；独立留出集对 context 题明确要求“只输出 T 开头的工单号”，42/42 通过。

## 5. 独立留出集（冻结、与回归/校准隔离）

新增 `dataset/generate_agent_holdout.py` 与生成文件 `dataset/agent-holdout.jsonl`：seed `20261231`，14 个变体 × 3 难度 × 4 任务类型 = **168 题**（每类型 42、每难度 56），168 个 prompt 互不重复；与 `agent-baseline.jsonl` 的 ID 交集 0、prompt 交集 0；不来自离线 28 题回归集，且未参与 INT8 固定校准（校准输入仍为 `mixed-3way` / `custom-16384` / 长工具输出，与本留出集隔离）。任务 ID、难度、工具依赖、fixture 和评分规则冻结，文件 SHA256：

`dfd592308f754b4de928052d03732fe7a73335987f5db399052c03746c41cdfd`

配置与本地 24 题相同（B0 native / I2 int8，trace 开用于执行回查，评分/重试规则不变），按任务 ID 配对比较：

| 指标 | B0 | I2 |
| --- | ---: | ---: |
| 完成 | 168/168 | 168/168 |
| 成功 | 152/168（90.48%） | 153/168（91.07%） |
| classify | 42/42 | 42/42 |
| context_lookup | 42/42 | 42/42 |
| file_lookup | 42/42 | 42/42 |
| reasoning | 26/42 | 27/42 |
| 成功→失败 lost | — | 0 |
| 失败→成功 gained | — | 1（`holdout-reason-hard-06`） |
| 配对成功率差 Δ | — | +0.595 pp（单侧 95% 下界 **−1.767 pp**） |

按 `dataset/mixkv-eval/compare_kv.py tasks` 的保守口径（配对退化概率的 Clopper–Pearson 单侧 95% 上界取负，忽略改善项），n=168、lost=0 时下界为 −1.767 pp，**满足 ≥−2 pp 的独立留出集质量条件**。按难度：easy 56/56 对 56/56、medium 49/56 对 49/56、hard 47/56 对 48/56。I2 trace 210/210 轮匹配，全部实际/执行 `int8`，graph replay 1788/1788（decode），fallback 0，历史 gather 0，最大 8 层 native decode / 8 FIA；B0 210/210 轮无 `mixed_kv_forward` 记录（原生路径）。

边界：这是无沙箱合成留出集，不等同于真实容器/外部工具 Agent 验收；open trace 的耗时不可用于速度结论。质量条件通过不改变“固定精度性能未放行、BF16 默认、I2 默认关闭”。

## 6. 复现与回滚

```bash
cd MixPrecision
python3 dataset/generate_agent_holdout.py   # 固定 seed 20261231，168 题
# B0: --kv-cache-precision native；I2: --kv-cache-precision int8
python3 dataset/harness/run_local_agent_baseline.py \
  --dataset dataset/agent-holdout.jsonl --model Qwen3.5-4B \
  --base-url http://127.0.0.1:<port> --kv-cache-precision int8 \
  --trace-log <server.log> --output I2-holdout.json --tag holdout-I2
python3 dataset/mixkv-eval/compare_kv.py tasks B0-holdout.json I2-holdout.json \
  --output compare-holdout
```

回滚：Q 改动仅在 MixPrecision runner/评测数据与文档；不修改服务端代码，不改变默认精度，关闭 runner 的 `--kv-cache-precision`（恢复 `native`）即可回到旧调用行为。

## 7. 原始数据

- [local24 B0](raw/2026-12-31_pr57-q/B0-local24.json)、[local24 I2](raw/2026-12-31_pr57-q/I2-local24.json)、[local24 compare](raw/2026-12-31_pr57-q/compare-local24.md)
- [holdout B0](raw/2026-12-31_pr57-q/B0-holdout.json)、[holdout I2](raw/2026-12-31_pr57-q/I2-holdout.json)、[holdout compare](raw/2026-12-31_pr57-q/compare-holdout.md)
- [holdout manifest](raw/2026-12-31_pr57-q/holdout-manifest.json)、[context audit](raw/2026-12-31_pr57-q/context-audit.json)、[execution trace summary](raw/2026-12-31_pr57-q/execution-trace-summary.json)
