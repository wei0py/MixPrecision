# MixKV INT4 / decode 优化 910B 复测（Qwen3.5-4B，2026-12-28）

日期：2026-12-28。对象：MixPrecision `main` [`c09ceee`](https://github.com/wei0py/MixPrecision/commit/c09ceee83fb1679c4a35618fac9cf038b37854a0) 上的 `dataset/mixkv-perf` 与无沙箱 `dataset/harness`。引擎为合并候选 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) + [vLLM-Ascend `47d1bbb`](https://github.com/wei0py/vllm-ascend/commit/47d1bbbe3403d04352e1dda0c3e04fc1823d285d)。模型 Qwen3.5-4B，Ascend 910B 单卡，`TP=PP=DP=1`。

本报告是引擎与离线 Harness 复测记录，**不是验收通过**。27B 本轮按要求未测。packed 容量、对照端 vanilla、全 INT8 c4 单独复跑未做。

## 结论

1. **三档同一 decode forward 混批功能通过。** `mixed_kv_smoke.py --mode int4 --optimize-decode`：非法精度 HTTP 400；bf16 / int8 / int4 各生成 16 tokens。worker trace 确认同一纯 decode forward 的 `executed_formats={"bf16":8,"int8":8,"int4":8}`，且 `fia_calls=8`。`mixed-3way` c3 smoke 9/9 成功。
2. **固定页 A/B 有小幅收益，但混批仍明显慢于全 BF16。** 同一 `burst-schedule`、同一客户端、`--schedule --concurrency 4`、关闭 trace，只切换 `optimize_decode`：关闭约 19.49 tok/s，打开约 20.72 tok/s，相对约 +6.3%；TPOT p50 从 0.203s 降到 0.190s。首轮同负载混批约 19.7 tok/s，对照全 BF16 约 53.1 tok/s。打开优化后仍无吞吐收益。
3. **客户端并发升高后吞吐上升，但 mixed 的 TPOT 明显高于单精度。** `run_batch_sweep.py` 在 `mixed-3way` 全 63 条、`bf16/int8/int4/mixed`、并发 `1,2,4,8,16` 上全部成功。这些是客户端并发数字，同批以 worker trace 为准。扫描时服务打开了 trace 与 `optimize_decode`。
4. **无沙箱质量题请求都能完成，工具题成功率低于检索/摘录题。** 离线客户端 28 题完成 28、成功 21。Pi harness 28 题完成 28、成功 23。完成数与成功数分开统计。BF16 / INT8 / INT4 都有评分失败，样本太小，不能当作精度策略结论。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡 |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | 0.35.0，合并候选 `08bdd90` |
| vLLM-Ascend | 合并候选 `47d1bbb` |
| 模型 | Qwen3.5-4B |
| MixPrecision | `main` `c09ceee` |
| 服务 | `--dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling --no-enable-prefix-caching --max-model-len 4096 --gpu-memory-utilization 0.5 --max-num-seqs 16`，`mixed_kv_cache_config.enabled=true`，`packed_pages=false` |

## 1. 三档 smoke

| 项 | 结果 |
| --- | --- |
| 非法 `kv_cache_precision` | HTTP 400 |
| bf16 / int8 / int4 探针 | 各 16 tokens |
| 同一纯 decode forward | `executed_formats={"bf16":8,"int8":8,"int4":8}`，`fia_calls=8` |
| `mixed-3way.jsonl`，limit 9，c3 | 9/9 成功，0 失败，输出约 9.54 tok/s，TPOT p50 0.313s，TTFT p95 0.588s |

## 2. 固定页 A/B：`burst-schedule`

同一 fixture（BF16/INT8 各 32 条）、同一模型快照、同一客户端，`--schedule --concurrency 4`，关闭 trace，只切换 `optimize_decode`。

| `optimize_decode` | 成功/失败 | 输出 tok/s | TPOT p50 / p95 | TTFT p95 | wall |
| --- | --- | ---: | --- | ---: | ---: |
| false | 64/0 | 19.49 | 0.203s / 0.205s | 0.447s | 210.2s |
| true | 64/0 | 20.72 | 0.190s / 0.201s | 0.514s | 197.7s |

打开优化后输出吞吐约 +6.3%，TPOT p50 约 -6.2%。TTFT p95 这次从 0.447s 升到 0.514s，单次 A/B 不能把它写成稳定回退。相对首轮对照全 BF16 同负载约 53.1 tok/s，混批仍慢约 2.6 倍。

## 3. 其他引擎负载

下列运行打开了 `optimize_decode=true` 与 trace。

| 负载 | 并发 | 成功/失败 | 输出 tok/s | TPOT p50 | TTFT p95 |
| --- | ---: | --- | ---: | ---: | ---: |
| `mixed-50.jsonl` 交错 bf16/int8 | 4 | 64/0 | 20.68 | 0.192s | 0.360s |
| `burst-schedule-3way.jsonl` | 4 | 63/0 | 12.40 | 0.314s | 0.560s |

`mixed-50` 已改为交错排列。本轮没有单独保存该次 worker trace 摘要，同批是否混入以 smoke / 三档探针为准。

## 4. 客户端并发扫描

`run_batch_sweep.py --dataset mixed-3way.jsonl --batch-sizes 1,2,4,8,16 --modes bf16,int8,int4,mixed`。20 组全部 63/63 成功、0 失败。

输出 tok/s：

| 模式 | c1 | c2 | c4 | c8 | c16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 13.56 | 18.51 | 37.15 | 72.55 | 141.80 |
| int8 | 6.86 | 12.97 | 25.67 | 50.47 | 96.68 |
| int4 | 6.69 | 12.53 | 24.20 | 46.05 | 83.08 |
| mixed | 8.18 | 9.07 | 12.45 | 24.41 | 47.17 |

TPOT p50：

| 模式 | c1 | c2 | c4 | c8 | c16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 0.074s | 0.107s | 0.107s | 0.107s | 0.109s |
| int8 | 0.145s | 0.150s | 0.152s | 0.154s | 0.160s |
| int4 | 0.149s | 0.156s | 0.161s | 0.169s | 0.187s |
| mixed | 0.144s | 0.195s | 0.315s | 0.321s | 0.330s |

c16 时全 BF16 约 141.8 tok/s，纯 INT8 约 96.7，纯 INT4 约 83.1，mixed 约 47.2。INT8 / INT4 / mixed 仍慢于 BF16。mixed 在 c4 及以上 TPOT 约 0.31–0.33s。

## 5. 无沙箱 Harness

题库精度按 bf16 / int8 / int4 循环。离线客户端 `--concurrency 3`。Pi 为 `pi --print --no-tools --offline`，经精度代理注入 `vllm_xargs.kv_cache_precision`。

| 入口 | 数据集 | 完成 | 成功 |
| --- | --- | ---: | ---: |
| 离线客户端 | RULER 风格 | 6/6 | 6/6 |
| 离线客户端 | LongBench 风格 | 6/6 | 6/6 |
| 离线客户端 | BFCL 离线 | 8/8 | 5/8 |
| 离线客户端 | τ² Retail 离线 | 8/8 | 4/8 |
| 离线客户端 | 合计 | 28/28 | 21/28 |
| Pi | RULER 风格 | 6/6 | 6/6 |
| Pi | LongBench 风格 | 6/6 | 6/6 |
| Pi | BFCL 离线 | 8/8 | 5/8 |
| Pi | τ² Retail 离线 | 8/8 | 6/8 |
| Pi | 合计 | 28/28 | 23/28 |

失败都是请求完成但评分未过，不是超时或非零退出。这不是本栈全 BF16 Agent 基线。

## 未测

- Qwen3.8-27B-FP8 与双卡路径
- vanilla 对照端、全 INT8 c4 单独复跑
- packed 三档容量
- 官方 τ² / BFCL 全量与沙箱赛道
- 910C
