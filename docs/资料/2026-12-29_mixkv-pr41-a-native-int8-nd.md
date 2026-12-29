# PR #41 方案 A：原生 INT8 ND 分页直读实现记录

日期：2026-12-29。对应 [PR #41 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) 中的 A 线。起始提交为 vLLM `08bdd90` 与 vLLM-Ascend `cdeffbd`。本轮在独立分支实现并用独立单卡 910B4 验证，未与 Co-RSI 搜索树混用。

## 提交

| 仓库 | 分支 | 提交 | 状态 |
| --- | --- | --- | --- |
| vLLM | `mixkv/v0.35.0-int4` | `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3` | 未修改 |
| vLLM-Ascend | `goal/pr41-a-int8-nd-direct` | `7e3a396` | 基于 `cdeffbd`，尚未推送远端（本地分支） |

## 实现要点

- 在 `forward_mixed_kv` 的 legacy gather 前加入纯 INT8 原生分派，默认在可校准且未显式关闭 `native_int8_decode` 时启用。非纯 INT8、混合格式、在线转换和缺少校准的批次继续走旧路径。
- 首次写入前按层独立校准 K/V 逐通道静态 scale；prefill 与增量 decode 共用 INT8 ND 页。若请求已按原生布局写入后遇到混合格式批次，先将其已经驻留的页转换回旧 BF16 行布局再回退，保证存量请求可继续完成。
- 预填和增量写入只用真实 INT8 ND 页，复用既有 kernel block table（vLLM 已将 640 逻辑块展开为 5 个 128-token 页）。新增独立的每层 INT8 ND 页存储，避免与带步长的 BF16 运行时页视图复用存储时产生布局冲突。
- 纯 INT8 单 token decode 直接调用 INT8 BNSD 分页 FIA，每层 1 次调用，共 8 次，不做历史 gather。新鲜 prefill 写入真实 INT8 页后，FIA 直接读取当前 BF16 行；chunked prefill 才从 INT8 页反量化历史。
- 启动阶段预热写入 kernel、页存储与 FIA 分派形状；trace 增加 `native_c8_layers`、`native_c8_decode_layers`、`native_c8_history_gathers` 字段。

## 910B 验证

环境：Qwen3.5-4B，单卡 Ascend 910B4，`TP=PP=DP=1`，CANN 9.3.0.P253；候选服务配置 `mixed_kv_cache_config.enabled=true, optimize_decode=true, fuse_decode_kv=true, fuse_decode_kv_write=false, trace=false`。

| 检查 | 结果 |
| --- | --- |
| CPU 单测 | `test_mixed_kv_native_c8.py` 与 `test_paged_c8.py` 共 20 项通过 |
| 混合精度回归 | `mixed_kv_smoke.py --mode int8 --optimize-decode` 退出码 0；混合 decode 每层 1 次 FIA，旧路径保持可用 |
| 纯 INT8 原生 trace | `mixed-3way` 纯 INT8 c16 的 127 个 decode forward 全部 `native_c8_decode_layers=8`、`native_c8_history_gathers=0`、`fia_calls=8`；3 个 prefill forward `native_c8_layers=8` |
| 输出一致性 | 离线 2 请求纯 INT8 生成 token 与旧路径一致；生成 8/8 token |

### 吞吐与延迟

同一卡、同一模型和负载，`mixed-3way.jsonl` 全 63 请求、c16、每请求 128 输出 token，trace 关闭：

| 路径 | 请求成功 | 输出 tok/s | TTFT P50/P95 (s) | TPOT P50/P95 (s) |
| --- | --- | ---: | --- | --- |
| 同轮原生全 BF16 | 63/63 | 209.98 | 0.267 / 0.685 | 0.0728 / 0.0746 |
| 原生 INT8 ND 直读 | 63/63 | 200.38 | 0.307 / 0.804 | 0.0760 / 0.0771 |

- 整模吞吐为同轮 BF16 的 95.4%，达到 95% 阶段目标；TPOT P95 增加约 3.4%，低于 5% 门槛。
- TTFT P95 增加约 17.4%，超过 5% 延迟门槛；本轮不把它记为验收通过。预热后在相同服务内复跑一轮，16 请求吞吐为 209.44 vs BF16 207.77 tok/s，TTFT P95 为 0.459 vs 0.416 s，稳态 prefill 仍略慢于 BF16。
- 对照旧路径同轮基线（PR #41 评测，`mixed-3way` c16）：吞吐约 107–111 tok/s，本实现把纯 INT8 从约 0.57× BF16 提升到约 0.95–1.01×。
- `burst-schedule` c4 混合格式回退 64/64 成功，25.29 tok/s；`custom-16384` 单请求纯 INT8 成功，9.49 tok/s，TTFT 1.288 s。27B、packed、沙箱未测。

## 已知限制与下一步

- TTFT P95 仍高于 5% 门槛，主要差在 prefill 相对 BF16 的稳态开销，需要继续收敛 prefill 写入/排布和 FIA 首次形状开销。
- 原生 INT8 ND 页目前为每层独立 sidecar，未复用 BF16 缓存池的容量，不把容量收益计入 A 线结果；共享页池留给 D1。
- 混合格式回退的驻留转换路径只在单元逻辑中覆盖，尚未在长上下文混合切换上做专项压测。
