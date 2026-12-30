# PR #44：A1 恢复与固定校准、A2 限量筛选 910B4 结果

日期：2026-12-30。对应 [PR #44 任务清单](https://github.com/wei0py/MixPrecision/pull/44) 中的 **A1 异常恢复与固定校准**、**A2 限量筛选**。所有数字来自 910B4 实机；本页区分完成状态与未验收项。

## 1. 版本与配置

| 项 | 值 |
| --- | --- |
| vLLM | `wei0py/vllm` `mixkv/v0.35.0-int4` `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3`（未修改） |
| vLLM-Ascend | 分支 `goal/pr41-a1-a2-mixed-layout`：`5e5545e`（A2 旧布局子批融合）、`7959631`（split smoke 与验证脚本修复；A2 筛选被测提交）、`02e457e`（新增 A1 恢复 e2e 脚本，仅测试代码） |
| 模型与环境 | Qwen3.5-4B，BF16 权重/激活，单卡 Ascend 910B4（32GB），`TP=PP=DP=1`，CANN 9.3.0.P253，Python 3.12.13 |
| 固定校准 | 冻结 JSON（快照目录名 + `config.json` SHA256 绑定，8 个 attention 层）；采集/留出集与 #46 相同：最大通道饱和率 3.91%（阈值 5%） |
| 隔离 | NPU 2/3 单卡测试；A2 筛选全程同卡，未改推理后端业务逻辑 |

- A1：`split_mixed_layout=false`，`native_int8_decode=true`，`optimize_decode=true`，`fuse_decode_kv=true`，`fuse_decode_kv_write=false`，`trace=true`、`verify_fused_decode_kv=true` 仅用于正确性。
- A2 筛选：同一服务配置下 `trace=false`、`verify_fused_decode_kv=false`，开启 `native_int8_decode=true`、`split_mixed_layout=true`、`fuse_decode_kv=true`、`fuse_decode_kv_write=false`，固定校准文件；BF16 臂使用同一服务配置并把请求强制为 BF16。

## 2. A1 恢复与固定校准

### 2.1 中间层故障注入与整批重算（910B 通过）

用仓库新增的 `tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_a1_recovery_verify.py` 在进程内运行真实模型与 A1 路径，在单次 mixed migration 的第 5 个 attention 层（`layers.19`）注入一次 `NativeC8LayoutError`：

| 检查 | 结果 |
| --- | --- |
| 注入前已成功转换层 | 前 4 层 `layers.3/7/11/15` |
| 注入位置 | `layers.19`；故障前该请求已有 4 个输出 token |
| `failed_recving` / `_handle_failed_recving` | 恰好 1 次，失败集合与受影响集合都包含同批的 INT8 和 BF16 两个请求 |
| 抢占 | 2 个请求各被抢占 1 次：`num_preemptions 0→1`、状态 `PREEMPTED`、`num_computed_tokens=0` |
| 循环抢占/重复输出 | 未出现：仅 1 次失败事件、2 次抢占调用，请求完成步数 29（无注入对照 32），最终 token 长度严格为 32/8 |
| 重算输出对齐 | 注入后两个请求的最终 token 序列与「两请求同时从 legacy 开始」的无注入对照**逐 token 相同** |
| 恢复后 trace | 失败后的首个完整 forward 两个请求 `resident=None`、决策均为 `legacy`；后续 decode 为 `legacy + legacy`，`fused_kv_layers=8`、`verified_fused_kv_layers=8`、无迁移或历史 gather |

原始记录见 [A1 recovery JSON](raw/2026-12-30_pr41-a1-recovery.json)。

### 2.2 同精度异布局 A1 迁移（910B 通过）

关闭拆批，先让一个纯 INT8 请求驻留 native，再加入同精度但带 `convert_flag` 的 legacy INT8 请求：

- trace 记录 `migrating=[sp-native]`、`converted=[sp-native]`、`decisions` 两者均为 `legacy`；8 层全部迁移，`native_c8_migrated_layers=8`，迁移字节 `6,672,640`，该层 FIA 回到旧路径的 8 次。
- legacy 请求最终 16 token 与单独 legacy 基线逐 token 相同；native 请求完成 24 token；无失败事件、无抢占。

### 2.3 固定校准的独立长工具任务质量（910B 通过）

用固定校准文件在 28 条独立的无沙箱任务上对比 BF16 与纯 INT8 完成/成功数（任务集未参与校准采集；覆盖长日志精确检索与工具 JSON 调用）：

| 数据集 | BF16 完成/成功 | 固定 INT8 完成/成功 |
| --- | ---: | ---: |
| `longbench-offline`（长日志 ticket 精确匹配） | 6/6，6/6 | 6/6，6/6 |
| `ruler-niah`（长上下文针检索） | 6/6，6/6 | 6/6，6/6 |
| `bfcl-offline`（工具调用 JSON） | 8/8，5/8 | 8/8，5/8 |
| `tau2-retail-offline`（离线零售工具调用） | 8/8，4/8 | 8/8，4/8 |
| **合计** | **28/28，21/28** | **28/28，21/28** |

逐条成功数完全一致；仅 `bfcl-offline-parallel` 的失败输出文本不同（两档均失败）。原始摘要见 [固定校准任务质量 JSON](raw/2026-12-30_pr41-calibration-task-quality.json)。CPU 单测在 `7959631` 为 **73 passed**。

## 3. A2 限量筛选

### 3.1 验证脚本修复与正确性（910B 通过）

`7959631` 修复：

- 离线 probe 透传 `native_int8_decode` 与 `native_int8_calibration_file`；`--split-mixed-layout` 强制启用 native、优化校验、融合读取与逐位验证配置。
- split 验证器不再跳过融合计数；对一条 BF16 + 一条 INT8 的混合 decode 要求：16 次 FIA、8 个 native 层、8 个 native decode 层、8 个 fused 层、8 个 verified fused 层、`native_c8_history_gathers=0`、`native_c8_migration_bytes=0`、直读覆盖率 0.5。CPU 反例测试对缺一层的 `fused_kv_layers` / `verified_fused_kv_layers` / `native_c8_decode_layers` 及历史 gather 非零均能拦截。
- 新增非连续行/请求重排 CPU 用例：legacy 子批为全局第 0、2 行且精度顺序重排为 `[bf16, legacy_int8]`，验证局部表、`[1,0]` 重排、按原行写回、当前 token 写入和输出与稠密参考一致。

910B 结果：

- `mixed_kv_smoke.py ... --mode int8 --optimize-decode --split-mixed-layout --native-int8-decode --native-int8-calibration-file ...` 退出码 0；15 个混合 decode forward 的 trace 均为 `fia_calls=16`、`native_c8_decode_layers=8`、`fused_kv_layers=8`、`verified_fused_kv_layers=8`、`native_c8_history_gathers=0`、`native_c8_migration_bytes=0`、`native_c8_direct_coverage=0.5`。
- `mixed_kv_a1_a2_verify.py --trace --verify-fused-decode-kv` 全部场景通过；4 请求交替顺序（`nc-int8-a,nc-bf16-a,nc-int8-b,nc-bf16-b`）的同批 decode 中 legacy 行是全局第 1、3 行（非连续），native 行是第 0、2 行；trace 为 `fia_calls=16`、`native_c8_decode_layers=8`、`fused_kv_layers=8`、`verified_fused_kv_layers=8`、`native_c8_history_gathers=0`、`native_c8_migration_bytes=0`、覆盖率 0.5，4 个请求输出均与对应纯基线逐 token 相同。

证据见 [A2 smoke/e2e JSON](raw/2026-12-30_pr41-a2-smoke-e2e.json)。

### 3.2 `mixed-50` c16 限量筛选（两块均未通过，停止该版本）

固定 `mixed-50.jsonl` c16（64 请求：32 BF16 + 32 INT8，每条输出 128 token），同卡 NPU 2、同一服务、等量预热各 1 轮（预热轮不计分：A2 176.45 tok/s，BF16 214.05 tok/s），随后按 ABBA、BAAB 各 4 次运行，共 8 次；关闭 trace、验证和融合写入。原始摘要见 [筛选 JSON](raw/2026-12-30_pr44-a2-screen-abba-baab.json)。

| 运行 | 臂 | 成功 | 输出 tok/s | 端到端 P95 (s) | TTFT P95 (s) | TPOT P95 (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A2 | 64/64 | 182.16 | 11.388 | 0.5191 | 0.08622 |
| 2 | BF16 | 64/64 | 212.66 | 9.801 | 0.4146 | 0.07408 |
| 3 | BF16 | 64/64 | 211.14 | 9.799 | 0.4160 | 0.07457 |
| 4 | A2 | 64/64 | 181.60 | 11.423 | 0.5196 | 0.08654 |
| 5 | BF16 | 64/64 | 210.01 | 9.996 | 0.4085 | 0.07666 |
| 6 | A2 | 64/64 | 178.93 | 11.670 | 0.5252 | 0.08823 |
| 7 | A2 | 64/64 | 180.44 | 11.454 | 0.5192 | 0.08724 |
| 8 | BF16 | 64/64 | 211.33 | 9.832 | 0.4162 | 0.07432 |

每块按臂取几何均值，计算 A2/BF16：

| 块（顺序） | A2 几何均值 tok/s | BF16 几何均值 tok/s | 吞吐比 | TTFT P95 比 | TPOT P95 比 | 吞吐 ≥0.95 | TTFT/TPOT P95 ≤1.05 | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ABBA（1–4） | 181.88 | 211.90 | **0.8584** | **1.2506** | **1.1622** | 否 | 否 | 未通过 |
| BAAB（5–8） | 179.68 | 210.67 | **0.8529** | **1.2662** | **1.1623** | 否 | 否 | 未通过 |

**停止条件触发：** ABBA 与 BAAB 两块均未通过吞吐 ≥0.95、TTFT P95 与 TPOT P95 比均 ≤1.05 的门槛，按 PR #44 规则**停止 `5e5545e` 加本次验证修复这一版的 A2 计时与优化**；不开启独立验收，不将筛选样本并入下界。`split_mixed_layout` 保持默认关闭，不阻塞多卡 P1、D1 或纯 INT8 路径。

## 4. 结论与未验收项

- **A1 恢复与校准：完成本项验证。** 910B 中间层故障注入后整批 invalid、抢占重算、token 对齐，无重复输出或循环抢占；同精度异布局 8 层迁移通过；固定校准独立长工具任务成功数与 BF16 相同（21/28），完成数 28/28。
- **A2 限量筛选：完成筛选并停止该版本。** smoke 配置/融合计数、非连续行写回和实际融合已验证；两块筛选均未达性能门槛（吞吐比 0.8584/0.8529，TTFT/TPOT P95 均显著高于 1.05），默认关闭。
- 未测：27B、910C、TP2 图、D1 共享页池、Sandbox 全量任务质量；均不属于本两项任务。
