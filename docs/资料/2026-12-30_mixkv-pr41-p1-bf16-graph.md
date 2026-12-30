# PR #41 P1：纯 BF16 固定页 ACL Graph 回放实现记录

日期：2026-12-30。对应 [PR #41 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) 中的 P1 线。起始提交为 vLLM `08bdd90` 与 vLLM-Ascend `624d2b7`。本轮在独立分支直接迭代并用单卡 910B4 验证，未改 vLLM，未使用 Co-RSI 搜索。

## 提交

| 仓库 | 分支 | 提交 | 状态 |
| --- | --- | --- | --- |
| vLLM | `mixkv/v0.35.0-int4` | `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3` | 未修改 |
| vLLM-Ascend | `goal/pr41-p1-bf16-graph` | `27a50dd`（基于 `624d2b7`） | 已推送远端 |

## 实现要点

- `MixedKVCacheConfig` 增加默认关闭的 `graph_decode: bool = False`，并在 `additional_config.mixed_kv_cache_config` 中接受该字段。`configure_mixed_kv` 仅在 `graph_decode=true` 时放宽 `--enforce-eager` 要求，同步调度、无前缀缓存、单卡、BF16、ND 缓存等其余限制保持不变；默认 `graph_decode=false` 行为不变。
- V2 runner 在选图前判断 MixedKV 批次资格：仅固定页、纯 BF16、单 token decode、请求数不超过 16 的批次允许走 ACL Graph；prefill、混合格式、驻留转换、packed 页、缺失格式、超过 16 请求或非单 token 批次在选图前关闭 decode 图资格并回退 eager；资格满足但分派未命中图时记录 `shape_mismatch` 回退。
- 复用现有 FULL_DECODE_ONLY ACL Graph、固定地址输入和每步刷新的有效行、长度、slot、页表与 GDN 索引。纯 BF16 固定页继续走现有 BF16 attention 路径，不新增页存储或额外舍入。vLLM V2 kernel warmup 手工构造、没有格式决策的合成批次按 BF16 eager 处理。
- 当 `trace=true` 时，每条 `mixed_kv_forward` 记录增加 `graph_replayed`（bool）与 `graph_fallback_reason`（string 或 null），并附带累计 `graph_replays`、`graph_fallbacks`。图回放不执行 Python attention forward，因此回放命中时按捕获的 full-attention 层数补齐 `attention_layers`、`executed_formats` 与 `fia_calls`。

## 910B 验证

环境：Qwen3.5-4B，单卡 Ascend 910B4，`TP=PP=DP=1`，CANN 9.3.0.P253。服务不传 `--enforce-eager`，使用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`；候选 `mixed_kv_cache_config` 启用 `enabled=true, graph_decode=true`，其余 decode 优化与融合开关保持关闭。计时关闭 `trace`。

| 检查 | 结果 |
| --- | --- |
| CPU 单测 | `test_mixed_kv_graph.py`、`test_mixed_kv.py`、`test_packed_mixed_kv.py` 共 52 项通过；`test_gdn_graph_state.py` 11 项通过 |
| 混合精度回归 | `mixed_kv_smoke.py --mode int8` 退出码 0，BF16/INT8 同 forward decode 通过；混合格式记录 `graph_replayed=false`、`graph_fallback_reason="mixed_formats"` |
| 纯 BF16 c16 图命中 | `mixed-3way` 限 16 条、并发 16、固定 `bf16`：16/16 成功，生成 2048 tokens，540.02 tok/s，TPOT P95 27.06 ms。最终 trace 469 条记录均有 `graph_replayed` 和 `graph_fallback_reason`；138 条纯 BF16 c16 decode 记录全部 `graph_replayed=true`，`attention_layers=8`、`executed_formats={"bf16":8}`、`fia_calls=8`。回放 418 条，回退原因计数为 `prefill=32`、`mixed_formats=15`、`missing_formats=4`（kernel warmup） |
| 输出一致性 | 与同机 native 全 BF16 对比：并发 c16 16 条 `mixed-3way` 贪心输出逐 token 一致；边界 127/128/129、639/640/641 token 提示各生成 24 token 一致；短/长请求交替及重复请求替换波次共 5 条全部一致（24/16/24/24/24 token）；全部匹配 |
| 长上下文诊断 | `custom-16384` 单请求纯 BF16：候选与 native 均 1/1 成功；候选 TTFT 1.250 s、TPOT 20.06 ms、wall 1.874 s，native TTFT 1.259 s、TPOT 19.94 ms、wall 1.880 s；单请求 decode 亦命中图回放 |
| 混合格式回退 | `burst-schedule` c4 混合精度 64/64 成功；`trace=true` 下混合格式 decode 全部回退 eager 并记录原因，不误走图回放 |
| 独立 profile | 纯 BF16 c16 同负载 `torch_npu.profiler` profile：Computing 2.906 s（73.86%）、Free 1.029 s（26.13%）、Stage 3.935 s，69,231 条 kernel 记录；达到 Computing ≥55% |

### 成对吞吐与延迟

同一张 910B4 依次启动 native 全 BF16（不启用 MixKV）与候选（`enabled=true, graph_decode=true`），`mixed-3way.jsonl` 全 63 请求、c16、每请求 128 输出 token，trace 关闭，按 `native → candidate → candidate → native` 两轮成对：

| 轮次 | 路径 | 请求成功 | 输出 tok/s | TTFT P50/P95 (s) | TPOT P50/P95 (s) |
| --- | --- | ---: | ---: | --- | --- |
| r1 | 同轮 native 全 BF16 | 63/63 | 538.78 | 0.275 / 0.524 | 0.0269 / 0.02768 |
| r1 | P1 候选 | 63/63 | 536.98 | 0.260 / 0.507 | 0.0270 / 0.02796 |
| r2 | P1 候选 | 63/63 | 536.13 | 0.275 / 0.510 | 0.0271 / 0.02783 |
| r2 | 同轮 native 全 BF16 | 63/63 | 536.27 | 0.275 / 0.542 | 0.0270 / 0.02780 |

- 候选两轮均值：输出 536.55 tok/s，TPOT P95 27.90 ms，TTFT P95 0.509 s；native 两轮均值：537.52 tok/s，TPOT P95 27.74 ms，TTFT P95 0.533 s。
- 成对 TPOT 比（native/candidate）为 `0.98995` 与 `0.99914`，均值 `0.9945`，单侧 95% 下界 `0.9655`，高于 0.95；吞吐为同轮 BF16 的 99.8%。达到 TPOT ≤40 ms、输出 ≥380 tok/s 和独立 profile Computing ≥55% 阶段目标。
- 纯 BF16 候选与 native 走相同的图回放路径；MixedKV 侧每步只增加格式调度、步骤记录与 trace 字段维护，成对差异在噪声范围内。

## 已知限制与下一步

- 图回放只覆盖固定页、纯 BF16、单 token decode、≤16 请求；混合格式、INT8/INT4、packed 页、prefill 和驻留转换仍回退 eager。纯 INT8 原生直读与同请求异构 KV 分别由 PR #41 的 A（P2）和 D 线推进。
- 资格判断与回退原因由 CPU 单测覆盖；本轮未测 27B、packed 容量、910C 与沙箱，也未做多日/多机复验。
- 远端分支：`origin/goal/pr41-p1-bf16-graph`（vLLM-Ascend `27a50dd`，MixPrecision 本报告分支）。
