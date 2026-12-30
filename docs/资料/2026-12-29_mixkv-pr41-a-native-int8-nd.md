# PR #41 方案 A：原生 INT8 ND 分页直读实现记录

日期：2026-12-29。对应 [PR #41 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) 中的 A 线。起始提交为 vLLM `08bdd90` 与 vLLM-Ascend `cdeffbd`。本轮在独立分支实现并用独立单卡 910B4 验证，未与 Co-RSI 搜索树混用。

## 提交

| 仓库 | 分支 | 提交 | 状态 |
| --- | --- | --- | --- |
| vLLM | `mixkv/v0.35.0-int4` | `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3` | 未修改 |
| vLLM-Ascend | `goal/pr41-a-int8-nd-direct` | `062ec4a`（含 `7e3a396`） | 基于 `cdeffbd`，已推送远端 |

## 实现要点

- 在 `forward_mixed_kv` 的 legacy gather 前加入纯 INT8 原生分派；开关 `native_int8_decode` 默认关闭，显式设为 `true` 时启用。非纯 INT8、混合格式、在线转换和缺少校准的批次继续走旧路径。
- 首次写入前按层独立校准 K/V 逐通道静态 scale；prefill 与增量 decode 共用 INT8 ND 页。若请求已按原生布局写入后遇到混合格式批次，先将其已经驻留的页转换回旧 BF16 行布局再回退，保证存量请求可继续完成。
- 预填和增量写入只写新增 token，使用真实 INT8 ND 页并复用既有 kernel block table（vLLM 已将 640 逻辑块展开为 5 个 128-token 页）。新增独立的每层 INT8 ND 页存储，避免与带步长的 BF16 运行时页视图复用存储时产生布局冲突。
- 纯 INT8 单 token decode 直接调用 INT8 BNSD 分页 FIA，每层 1 次调用，共 8 次，不做历史 gather。prefill 写入真实 INT8 ND 页，同时在运行时 BF16 页中写入当前 token，用 BF16 TND 分页 FIA 完成任意 query 长度的 prefill，不再把历史展开成 BF16 TND；混合 decode/prefill 批次拆成 INT8 BNSD decode 与 BF16 TND 分页 prefill。
- 启动阶段预热写入 kernel、页存储、校准 op 与 paged FIA/BNSD 形状；缓存每步 prefill 拆分元数据、索引、页视图与直接 Triton launcher；trace 增加 `native_c8_layers`、`native_c8_decode_layers`、`native_c8_history_gathers` 字段。

## 910B 验证

环境：Qwen3.5-4B，单卡 Ascend 910B4，`TP=PP=DP=1`，CANN 9.3.0.P253；候选服务配置 `mixed_kv_cache_config.enabled=true, optimize_decode=true, fuse_decode_kv=true, fuse_decode_kv_write=false, trace=false`。

| 检查 | 结果 |
| --- | --- |
| CPU 单测 | `test_mixed_kv_native_c8.py` 与 `test_paged_c8.py` 共 20 项通过 |
| 混合精度回归 | `mixed_kv_smoke.py --mode int8 --optimize-decode` 退出码 0；混合 decode 每层 1 次 FIA，旧路径保持可用 |
| 纯 INT8 原生 trace | `mixed-3way` 纯 INT8 的 decode forward 全部 `native_c8_decode_layers=8`、`native_c8_history_gathers=0`、`fia_calls=8`；prefill forward `native_c8_layers=8`。离线 2 请求纯 INT8 trace 亦为每层 8 次 FIA、无历史 gather |
| 输出一致性 | 离线 2 请求纯 INT8 生成 token 与旧路径一致；生成 8/8 token |

### 吞吐与延迟

同一卡、同一模型和负载，`mixed-3way.jsonl` 全 63 请求、c16、每请求 128 输出 token，trace 关闭：

| 路径 | 请求成功 | 输出 tok/s | TTFT P50/P95 (s) | TPOT P50/P95 (s) |
| --- | --- | ---: | --- | --- |
| 同轮原生全 BF16 | 63/63 | 204.24 | 0.261 / 0.718 | 0.0744 / 0.0767 |
| 原生 INT8 ND 直读 | 63/63 | 208.05 | 0.270 / 0.738 | 0.0729 / 0.0747 |

- 成对同轮整模吞吐为 BF16 的 101.9%，达到 95% 阶段目标并超过 100%；TPOT P95 低约 2.6%（下降），TTFT P95 增加约 2.8%，低于 5% 门槛。
- 环境在同日不同批次有约 5% 波动（较早 BF16 单轮为 209.98 tok/s、99 项；较晚为 198.64），因此只使用同卡相邻成对结果作比较；单轮结果仍需复验。最初实现 TTFT P95 +17.4%，经 paged BF16 prefill、预热与索引/launcher 缓存后收敛到 +2.8%。
- 对照旧路径同轮基线（PR #41 评测，`mixed-3way` c16）：吞吐约 107–111 tok/s，本实现把纯 INT8 从约 0.57× BF16 提升到约 1.02×。
- `burst-schedule` c4 混合格式回退 64/64 成功，25.37 tok/s；`custom-16384` 单请求纯 INT8 成功，9.74 tok/s，TTFT 1.259 s。27B、packed、沙箱未测。

## 完整测试报告

完整的命令、原始摘要、正确性/trace 证据与回归结果见 [2026-12-30 完整测试报告](2026-12-30_mixkv-pr41-a-910B-test-report.md)。

## 已知限制与下一步

- 单轮成对结果已满足 TTFT/TPOT 与吞吐门槛，但仍需多轮交替复验以排除约 5% 的系统波动。
- 远端分支：`origin/goal/pr41-a-int8-nd-direct`（vLLM-Ascend `062ec4a`，MixPrecision 本报告分支）。
- 原生 INT8 ND 页目前为每层独立 sidecar，未复用 BF16 缓存池的容量，不把容量收益计入 A 线结果；共享页池留给 D1。
- 混合格式回退的驻留转换路径只在单元逻辑中覆盖，尚未在长上下文混合切换上做专项压测。
