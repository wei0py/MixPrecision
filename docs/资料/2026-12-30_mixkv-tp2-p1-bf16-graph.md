# PR #44：4B TP2 原生 BF16 基线与受限 P1 图回放

日期：2026-12-30。对应 [多卡 MixKV 与 ACL Graph 部署计划](2026-12-30_mixkv-tp-graph.md) 和 [RSI 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) 的 4B TP2 基线/P1 任务。起始提交为 vLLM `08bdd90` 与 vLLM-Ascend `27a50dd`（PR #41 P1 单卡分支）。本轮直接迭代并在同机两张 910B4 上验证，未改 vLLM。

## 提交

| 仓库 | 分支 | 提交 | 状态 |
| --- | --- | --- | --- |
| vLLM | `mixkv/v0.35.0-int4` | `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3` | 未修改 |
| vLLM-Ascend | `goal/pr44-p1-tp2-graph` | `02445a3`、`cbc9030`、`35d72ef`（基于 `27a50dd`） | 已推送远端 |

## 实现要点

- `configure_mixed_kv` 仅在 `graph_decode=true` 时允许单机 `TP=2`，继续要求 `PP=DP=PCP=DCP=1`、BF16、固定页、未量化权重、同步调度和无前缀缓存。`TP=2` 下拒绝 `packed_pages`；默认 `graph_decode=false` 和单卡 TP=1 行为不变。
- 两卡复用原生 TP 并行组和 HCCL 集合通信，纯 BF16 固定页继续走原生 BF16 attention 路径。V2 runner 的图资格只看共享的调度器格式决策与批次状态，不引入 rank 本地条件；两卡启动时均捕获 5 个 FULL_DECODE_ONLY 图形状（1/2/4/8/16 请求），纯 BF16 单 token decode、≤16 请求命中图，prefill/混合格式/转换/packed/shape mismatch 回退 eager。
- `mixed_kv_forward` trace 增加 `tp_rank` 和 `tp_world_size`，逐 rank 核对图选择、回退原因、层数、`fia_calls` 与写入。混合格式在 TP2 上继续走兼容 eager 路径。
- 精确提交 `cbc9030` 在 `trace=false` 的纯 BF16 固定页图路径跳过每步 `MixedKVStep` 构造与 contextvar 写入；`35d72ef` 让调度器只在 `auto` 请求出现时构造格式计算辅助字典，稳定路径不增加逐 token 主机同步。

## 910B4 验证

环境：同机两张 Ascend 910B4，Qwen3.5-4B，`TP=2`、`PP=DP=PCP=DCP=1`，CANN 9.3.0.P253。服务不传 `--enforce-eager`，使用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`。原生基线关闭 MixKV；P1 候选开启 `mixed_kv_cache_config.enabled=true, graph_decode=true`，其余 decode/融合开关关闭。计时关闭 `trace` 和 profiler。

| 检查 | 结果 |
| --- | --- |
| HCCL 与图捕获 | 两 worker 均以 `backend=hccl`、`world_size=2` 初始化（rank 0/1）；两卡各捕获 5 个 FULL 图，耗时 3 s、0.27 GiB/卡；KV cache 475,069 tokens（17,408 上下文 27.29× 并发） |
| CPU 单测 | `test_mixed_kv_graph.py`、`test_mixed_kv.py`、`test_packed_mixed_kv.py`、`test_gdn_graph_state.py` 共 69 项通过 |
| 混合回归 | `mixed_kv_smoke.py --mode int8` 退出码 0；TP2 下混合格式 21 条记录均 `graph_replayed=false`，原因 `mixed_formats=19`、`prefill=2` |
| 输出对齐 | 与同机 native TP2 对比 28 项贪心输出逐 token 一致：并发 c16 16 条、边界 127/128/129 与 639/640/641 token、短/长请求替换 5 波次、`custom-16384` 单请求 |
| 纯 BF16 c16 trace | 全 63 请求、c16、固定 `bf16`：每 rank 507 个 decode 步图回放、12 步回退；375/375 条纯 c16 记录 `graph_replayed=true`，`attention_layers=8`、`executed_formats={"bf16":8}`、`fia_calls=8`。两卡 519 组 forward 记录的请求、格式、回放标志与回退原因零差异 |
| 有效 token 覆盖率 | 同一 63 请求 trace：decode 步覆盖 507/516=98.26%，有效 decode token 覆盖 7954/8001=99.41%；其余 9 步是含 prefill 的混合步，按 P1 设计整批回退 eager |
| 每卡峰值与 HCCL profile | 63 请求计时期间 HBM 峰值 monitor：候选两卡 17,043 / 16,978 MB，native 17,044–17,042 / 16,980–16,977 MB。独立 profile 两 rank 各 79,695 条 kernel、8,580 次 `hcom_allReduce`，kernel 名称顺序与 HCCL 调用顺序完全一致 |
| 最慢 rank 与计算占比 | profile rank0：Computing 1.6487 s（50.74%）、Communication 0.3527 s（10.85%）、Free 1.2480 s（38.41%）、Stage 3.2494 s；rank1：Computing 1.6547 s（50.91%）、Communication 0.5326 s（16.39%）、Free 1.0628 s（32.70%）、Stage 3.2501 s。最慢 rank 为 rank1，仅多 0.7 ms（+0.02%） |

### 成对吞吐与延迟

`mixed-3way.jsonl` 全 63 请求、c16、每请求 128 输出 token，两张 910B4 同卡组按 native → P1 → P1 → native 运行；最终提交成对轮（r3）以及精简主机循环前的两轮（r1/r2）如下：

| 轮次 | 路径 | 请求成功 | 输出 tok/s | TTFT P50/P95 (s) | TPOT P50/P95 (s) |
| --- | --- | ---: | ---: | --- | --- |
| r1 | native TP2 BF16 | 63/63 | 672.34 | 0.277 / 0.445 | 0.02135 / 0.022159 |
| r1 | P1 TP2（精简前） | 63/63 | 661.23 | 0.268 / 0.565 | 0.02145 / 0.022226 |
| r2 | P1 TP2（精简前） | 63/63 | 655.41 | 0.312 / 0.565 | 0.02137 / 0.022610 |
| r2 | native TP2 BF16 | 63/63 | 671.10 | 0.267 / 0.447 | 0.02137 / 0.022114 |
| r3 | P1 TP2（最终） | 63/63 | 665.22 | 0.283 / 0.536 | 0.02141 / 0.022128 |
| r3 | native TP2 BF16 | 63/63 | 663.27 | 0.311 / 0.525 | 0.02122 / 0.022210 |
| trace on | P1 TP2（最终） | 63/63 | 672.00 | 0.274 / 0.464 | 0.02130 / 0.022086 |

- 最终成对轮（r3，同卡组）：P1 输出 665.22 tok/s 对 native 663.27 tok/s（100.3%），TPOT P95 22.13 对 22.21 ms（−0.37%），TTFT P95 +2.22%，两端均 63/63 成功；两项指标满足单卡阶段参考值（TPOT ≤40 ms、输出 ≥380 tok/s）。这次配对尚不能证明稳定优势。
- `cbc9030`/`35d72ef` 精简前候选轮吞吐为同轮 native 的 98.3%/97.7%；精简后最终成对轮与同轮 native 基本持平。系统仍有约 1%–2% 单轮波动，仍需多轮交叉复验。
- 纯 BF16 c16 的 trace 开启轮（672.00 tok/s）与 trace 关闭轮相当，日志开销未见显著影响。

## 已知限制与下一步

- 本轮只验证 4B、两张 910B4、单机 TP2；未测 TP4/TP8、27B、910C、沙箱、跨机和更长时间稳定性。FP8 权重兼容另验。
- 只开放固定页纯 BF16 单 token decode 的 P1；混合格式/INT8/INT4、packed 页、prefill 和驻留转换仍走 eager，packed 在 TP>1 明确拒绝。多卡原生 INT8 图、A1 异常恢复、D1 页回收和 Agent 验收不在本轮范围。
- TP2 profile 的 Computing 为 50.74%/50.91%，低于单卡 P1 的 73.86%；其中 HCCL 通信占 10.85%/16.39%，Free 占 38.41%/32.70%（未重叠通信）。
- 远端分支：`origin/goal/pr44-p1-tp2-graph`（vLLM-Ascend `35d72ef`，MixPrecision 本报告分支）。
