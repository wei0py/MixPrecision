# PR #44 固定页 INT8 4B 复验与固定页 INT8 图回放

日期：2026-12-30。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 本轮执行单：复验 Qwen3.5-4B 固定页 INT8 的现版 B0/B1/B2/I1，并在 Ascend `52cb41c` 上开发默认关闭的固定页 INT8 图开关 I2。本轮按 reviewer 要求在 I2 候选提交 `261b319` 上重新跑了完整五点×五组对照（含 I2），补齐页内容/逐 rank/HCCL 顺序证据；确认未达到固定精度放行门槛后按 PR #44 记录停止原因与未完成项。

## 1. 版本与环境

| 项 | 值 |
| --- | --- |
| vLLM | `wei0py/vllm` `mixkv/v0.35.0-int4` [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（未修改） |
| vLLM-Ascend 基线 | `goal/pr44-int8-baseline`（固定 `52cb41c`，PR [#8](https://github.com/wei0py/vllm-ascend/pull/8)） |
| vLLM-Ascend I2 候选 | 分支 `goal/pr44-tp2-int8` [`261b319`](https://github.com/wei0py/vllm-ascend/commit/261b319d429fca6dba8d096eda55c68221251c8e)（基于 `52cb41c`，已推送远端，PR [#10](https://github.com/wei0py/vllm-ascend/pull/10)），默认关闭 `native_int8_graph` |
| 模型 | Qwen3.5-4B，BF16 权重与激活，`config.json` SHA256 `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` |
| 固定校准 | 冻结 JSON，快照与 `config.json` 绑定；8 个全注意力层，全局 4 KV heads × head_dim 256，scale 公式 `1.25/127` |
| 环境 | Ascend 910B4（32 GiB）×4，CANN 9.3.0.P253，torch / torch_npu 2.13.0，Python 3.12.13 |
| 服务设置 | `--dtype bfloat16 --kv-cache-dtype auto --no-async-scheduling --no-enable-prefix-caching --max-num-seqs 32 --gpu-memory-utilization 0.75`（B0 使用部署默认异步/前缀；各对照同卡、同窗口、同预算） |
| 场景窗口 | S1/S2/S3/S4 `max_model_len=17408`；S5 `max_model_len=33792`；trace/profiler 计时关闭 |
| 最终复验 build 元数据 | 25 次五点对照 + 3 次 TP2 S3 运行全部为 `vllm-08bdd90/ascend-261b319/CANN-9.3.0.P253` |

说明：此前初筛在 I2 尚未提交的树上进行，build 元数据写成了基线 `52cb41c`，不能作为候选提交证据。本轮已在同一候选提交 `261b319` 上重跑全部 25 次，raw 目录中的 25 个场景结果和 compare 文件均已替换为 `261b319` 复验结果。

## 2. 同候选提交 `261b319` 五点复验（B0 / B1 / B2 / I1 / I2）

`dataset/run_eval.py --suite kv-eval` 五个固定场景，每组等量预热 1 条，计时关闭 trace/profiler。B0 为原生 BF16 图部署默认；B1 为关闭 MixKV 的 BF16 eager；B2 为 MixKV 固定页 BF16 图；I1 为 A1 固定页原生 INT8 eager；I2 为 A1 固定页原生 INT8 图（固定校准，`native_int8_decode=true`，A2/D1 关闭）。

S2 每组 4/4，S1 每组 64/64，其他场景每组 32/32，计时请求全部完成，0 失败；所有对照在相同卡、相同窗口与相同显存预算下运行。`相对 B0` 为整轮输出 tok/s 之比。S4 在 c16 下 32 条请求分两波运行、无抢占；S1 在 c32 下触发抢占与排队，按容量/退图场景单列。S5 的 SLO 为 0 是因为默认联合阈值要求 TTFT ≤2 s，32K 输入预填充/等待使 TTFT P95 约 16.5–17.3 s；吞吐、TTFT/TPOT 单独列出，S5 主要用于长度对照。

| 场景 | 组别 | 完成 | 失败 | 输出 tok/s | 相对 B0 | TTFT P95 s | TPOT P95 ms | E2E P95 s | SLO% | 抢占 | KVpeak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | B0 | 64/64 | 0 | 305.24 | 1.000 | 71.178 | 71.36 | 125.89 | 1.6% | 12 | 0.998 |
| S1 | B1 | 64/64 | 0 | 154.06 | 0.505 | 113.625 | 113.07 | 212.69 | 1.6% | 3 | 1.000 |
| S1 | B2 | 64/64 | 0 | 211.15 | 0.692 | 103.283 | 86.03 | 191.14 | 1.6% | 3 | 1.000 |
| S1 | I1 | 64/64 | 0 | 169.83 | 0.556 | 109.985 | 93.71 | 205.84 | 1.6% | 3 | 1.000 |
| S1 | I2 | 64/64 | 0 | 210.19 | 0.689 | 103.367 | 86.94 | 192.27 | 1.6% | 3 | 1.000 |
| S2 | B0 | 4/4 | 0 | 58.86 | 1.000 | 1.228 | 15.82 | 17.40 | 100.0% | 0 | 0.064 |
| S2 | B1 | 4/4 | 0 | 13.53 | 0.230 | 1.211 | 73.81 | 76.71 | 100.0% | 0 | 0.054 |
| S2 | B2 | 4/4 | 0 | 46.75 | 0.794 | 1.215 | 20.30 | 21.98 | 100.0% | 0 | 0.054 |
| S2 | I1 | 4/4 | 0 | 14.45 | 0.245 | 1.243 | 68.27 | 71.06 | 100.0% | 0 | 0.054 |
| S2 | I2 | 4/4 | 0 | 45.86 | 0.779 | 1.232 | 20.67 | 22.37 | 100.0% | 0 | 0.054 |
| S3 | B0 | 32/32 | 0 | 248.80 | 1.000 | 7.357 | 30.51 | 38.25 | 78.1% | 0 | 0.471 |
| S3 | B1 | 32/32 | 0 | 93.36 | 0.375 | 7.600 | 83.11 | 92.59 | 78.1% | 0 | 0.429 |
| S3 | B2 | 32/32 | 0 | 215.36 | 0.866 | 7.610 | 35.50 | 43.87 | 78.1% | 0 | 0.430 |
| S3 | I1 | 32/32 | 0 | 100.56 | 0.404 | 7.742 | 78.77 | 88.33 | 78.1% | 0 | 0.430 |
| S3 | I2 | 32/32 | 0 | 215.76 | 0.867 | 7.810 | 35.37 | 43.92 | 78.1% | 0 | 0.430 |
| S4 | B0 | 32/32 | 0 | 316.44 | 1.000 | 17.504 | 47.70 | 66.28 | 53.1% | 0 | 0.941 |
| S4 | B1 | 32/32 | 0 | 164.15 | 0.519 | 17.890 | 90.10 | 110.06 | 53.1% | 0 | 0.858 |
| S4 | B2 | 32/32 | 0 | 285.16 | 0.901 | 17.829 | 53.28 | 72.33 | 53.1% | 0 | 0.858 |
| S4 | I1 | 32/32 | 0 | 174.22 | 0.551 | 18.298 | 87.66 | 107.98 | 53.1% | 0 | 0.860 |
| S4 | I2 | 32/32 | 0 | 272.42 | 0.861 | 18.437 | 55.88 | 75.60 | 53.1% | 0 | 0.858 |
| S5 | B0 | 32/32 | 0 | 164.18 | 1.000 | 16.541 | 45.34 | 62.40 | 0.0% | 0 | 0.818 |
| S5 | B1 | 32/32 | 0 | 87.59 | 0.534 | 16.821 | 85.85 | 104.62 | 0.0% | 0 | 0.776 |
| S5 | B2 | 32/32 | 0 | 149.05 | 0.908 | 16.769 | 50.14 | 67.99 | 0.0% | 0 | 0.776 |
| S5 | I1 | 32/32 | 0 | 88.64 | 0.540 | 17.259 | 86.70 | 105.95 | 0.0% | 0 | 0.776 |
| S5 | I2 | 32/32 | 0 | 152.46 | 0.929 | 17.283 | 48.85 | 67.10 | 0.0% | 0 | 0.776 |

要点：

- 固定页 INT8 eager（I1）在长上下文仅约 B0 的 40%–54%；B2 图回放为 0.87–0.91× B0；I2 与 B2 接近（S3 1.002×、S5 1.023×、S4 0.955×）。
- I2 相对 I1 有明显图回放收益：S3 2.15×、S4 1.56×、S5 1.72×、S1 1.24×、S2 3.17×；但相对 B0 仍全部落后。
- 场景长度、窗口与显存预算：S1/S2/S3/S4 为 16,384 入 / 1,024 出，S5 为 32,768 入 / 1,024 出；S3 主验收目标为 I2 相对 B0 ≥1.20×，同提交单轮仍未达到（见第 5、6 节）。

## 3. I2 固定页原生 INT8 图回放

改动在 vLLM-Ascend 分支 `goal/pr44-tp2-int8` `261b319`，vLLM 核心未改。默认关闭，可单独回退：

- **开关与隔离**：`mixed_kv_cache_config.native_int8_graph` 默认 false，要求同时启用 `graph_decode` 与 `native_int8_decode`。`ModelAclGraphManager` 为 BF16 与 INT8 维护独立图字典 `native_c8_graphs`/`native_c8_graph_info`，按同一图描述符独立索引，禁止复用 BF16 图；关闭新开关仍保留 P1 和 A1 eager。
- **捕获与任务校验**：BF16 捕获完成后，仅在固定校准可用、8 个全注意力层页面与静态 scale 就绪时，对纯单 token decode 的图描述符再捕获一套 INT8 图。性能服务 `max_num_seqs=32` 时实际覆盖请求批次 `[1, 2, 4, 8, 16]`，>16 明确回退 eager（`request_count_exceeds_c16`）。每层同时捕获静态 scale 的 INT8 ND 页写入和 BNSD FIA；捕获任务记录层集合、写入调用和 FIA 任务数，与运行时 `expected_attention_layers` 逐项校验，格式/层数/任务数缺失或错配在选图阶段拒绝。
- **动态参数**：INT8 写入使用持久 slot-mapping 缓冲区的固定形状 PyTorch 图算子；BNSD FIA 通过 `UpdatableGraph` 的 `NativeC8GraphParamProvider` 在每步更新 `actual_seq_lengths_kv` 与 kernel block table。标签为 padding 的行（`PAD_SLOT_ID=-1`）写入保留 null page 0，不覆盖真实请求页。
- **执行前全组回退**：纯 INT8 decode 候选在 `gather_batch_req_state` 同时核对本地请求驻留布局为 `native`、无迁移、已捕获图有效；TP>1 时用 1 元素 FP32 all-reduce 汇总群内可用性，任一 rank 缺图或参数无效时全组回退 A1 eager，不会单 rank 独自走图。`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH{,_TP_RANK}` 用于故障注入测试。
- **trace**：新增 `graph_format` 与 `native_c8_graph_layers`；成功回放时记录 `graph_replayed=true`、`executed_formats={"int8":8}`、`fia_calls=8`、`native_c8_layers=8`、`native_c8_history_gathers=0`、`native_c8_direct_coverage=1.0`。这些计数来自捕获任务清单校验后的图标识，不冒充逐层 Python eager 执行。

## 4. 正确性、回退、页内容与 HCCL 证据

本次实现与实机验证覆盖：

- **CPU 单测**：`tests/ut/attention/test_mixed_kv*.py` **66 passed**（含新增 `test_mixed_kv_native_c8_graph.py`：开关依赖、动态参数 provider、图写入与参考页比对、缺图/布局/peer 回退判定）。
- **TP1 稳定 token 对照**（I2 vs I1，同固定校准与同 scale）：串行跨页边界 `127/128/129/639/640/641`、长请求 4096 入 24 出，以及相同提示词并发 2/4/8/16 请求，逐题贪心 token **0 差异**；全部请求均完成（`stable-I1.json` / `stable-I2.json`）。I1 在同输入同并发重复运行时自身也有 1–2 条并发请求的 token 漂移（batching/顺序数值差异），因此并发用例另用相同提示词与稳定串行用例复核，不把基线的批内漂移记成图回放错误。
- **TP1 trace 与执行路径**：正常运行 `mixed_kv_forward` 共 221 条真实记录：**197 条 graph_replayed=true**，全部 `graph_format=int8`、`attention_layers=8`、`executed_formats={"int8":8}`、`fia_calls=8`、`native_c8_layers=8`、`native_c8_decode_layers=8`、`native_c8_history_gathers=0`、`native_c8_direct_coverage=1.0`；其余 24 条为 prefill（预期 eager）。同一批请求在 I1 的 309 条记录全部 `graph_replayed=false`、`graph_decode_disabled`，`native_c8_decode_layers=8`，无历史 gather。完整 5 场景脚本批次还覆盖了 32 请求（`batch32` 32/32 完成）：17–32 实际解码批次均记录 `request_count_exceeds_c16` 回退，≤16 批次照常图回放（`smoke-I2.torch` trace 摘要：387 条图回放、55 条 prefill、10 条 `request_count_exceeds_c16`）。
- **负例：缺图/任务校验失败回退**：TP1 注入 `VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH=1` 后，197 条解码记录全部 `graph_replayed=false`、`graph_fallback_reason=native_c8_graph_unavailable`，同时仍执行 8 层 native decode（8 FIA、无 gather）；串行边界/长请求与 I1 逐 token 一致，无崩溃（`stable-I2-neg.json`）。
- **TP2 双卡正确性与全组回退**：在 NPU 组 TP=2 上，两 rank 均完成 8 层固定校准加载并各自捕获图；正常运行时两 rank 各 **197 条图回放**（层数 8、FIA 8、无历史 gather、direct coverage 1.0），prefill 48 条（每 rank 24）。串行跨页边界、长请求、same4/same16 与 I1 TP2 eager 逐 token 一致；same2/same8 的差异与 I1 基线自身的并发批内漂移一致。注入仅 rank 1 缺图（`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH_TP_RANK=1`）后，两 rank 各 197 条解码均 **0 图回放**：rank 1 记录 `native_c8_graph_unavailable`，rank 0 记录 `native_c8_graph_peer_unavailable`，两 rank 一致走 A1 eager（8 层 native decode）且无挂起/重复 token，串行用例与 TP2 I1 逐 token 一致（`tp2-stable-*.json`）。
- **I2 vs I1 eager 的页内容、页表、逐 rank 直接对照**：在基于 `261b319` 的临时验证 worktree 中加入仅测试用的状态导出 helper（不进入候选提交），离线 LLM 分别以 `native_int8_graph=true + graph_decode=true`（I2 图回放）与 `native_int8_graph=false`（I1 eager；TP2 保留 `graph_decode=true` 且 `enforce_eager=true` 的 I1 配置）运行相同固定校准、相同贪心请求，覆盖串行跨页边界 `127/128/129/639/640/641`、请求替换（新长请求与在途短请求并存）和 4 请求并发批。导出每层有效 token 的 K/V INT8 页行、block table、`num_computed_tokens`、k/v scale、inv/aq 与 fixed scales。结果：
  - **TP1**：8 个用例（6 边界 + 请求替换 2 活跃请求 + 并发批 4 活跃请求），有效 token 页内容 K/V 张量 **192/192 逐元素完全一致**（0 mismatch），block table/`num_computed_tokens` **12/12 一致**，scale **384/384 一致**，fixed scales **64/64 一致**，8 层 `pages_ready` **64/64**。
  - **TP2**：每 rank 均覆盖相同 8 个用例；两 rank 分别与同 rank 的 I1 eager 对照，KV 页内容 **384/384 张量逐元素完全一致**（rank0/rank1 各 192/192，0 mismatch），block table **24/24 一致**，scale **768/768 一致**，fixed scales **128/128 一致**，8 层 `pages_ready` **128/128**。并发批 4 请求在两 rank 均实际活跃（每 rank 64 个 KV 张量一致）、请求替换为 2 活跃请求，边界与页表动态更新与 eager 完全一致。
- **TP2 I2 图回放 HCCL 顺序**：在 TP2 I2 服务上对一条 32-token 固定校准 INT8 请求做 profiler 抓取（先预热，采样前后请求 trace 显示两 rank 各 31 条 decode forward 全部 `graph_replayed=true`、`native_c8_decode_layers=8`、`native_c8_history_gathers=0`、`native_c8_direct_coverage=1.0`，另有 1 条 prefill）。导出两 rank `kernel_details.csv` 后按时间排序提取 `hcom_*`：每 rank **2143** 个事件（2111 `hcom_allReduce` + 32 `hcom_allGather`），规范序列 SHA256 均为 `e26ef6da7d3a839a7b2121d5f597bdbba0fd93a09e73b295010de1d24b9e3020`，exact sequence 也一致，**count=1 FP32 all-reduce 均为 0**。两 rank 顺序一致。[选图逻辑](https://github.com/wei0py/vllm-ascend/blob/261b319d429fca6dba8d096eda55c68221251c8e/vllm_ascend/worker/v2/model_runner.py#L1312-L1334)在 TP2 候选步调用全组检查，包含 `all_reduce` 和 `.item()`。当前计数不足以排除逐步同步，需另核实调用次数与采样口径。

## 5. 候选复验结果与质量回归

同候选提交 `261b319` 的五点结果见第 2 节。与同模式 BF16 及同精度 eager 的对照：

- **S3 主验收（16K c8，32 请求）**：I2 **215.76 tok/s**，B2 **215.36**（1.002×），I1 **100.56**（2.15×，图回放收益），B0 **248.80**（**0.867×**）。相对 B0 的目标 ≥1.20×（约 298.6 tok/s）未达到；TTFT P95 7.810 vs 7.357 s（+6.2%），TPOT P95 35.37 vs 30.51 ms（+15.9%），两项延迟退化均超过 5% 门槛。
- **S4（16K c16）**：I2 272.42，B2 285.16（0.955×），I1 174.22（1.56×），B0 316.44（0.861×）。
- **S5（32K c8）**：I2 152.46，B2 149.05（1.023×，单轮小幅领先但未达显著），I1 88.64（1.72×），B0 164.18（0.929×）；相对 B0 仍落后。
- **S1（16K c32）**：I2 210.19，B2 211.15（0.995×），I1 169.83（1.24×），B0 305.24（0.689×）；64/64 完成，发生排队/抢占，I2 与 B2 接近。
- **S2（16K c1）**：I2 45.86，B2 46.75（0.981×），I1 14.45（3.17×），B0 58.86（0.779×）；单请求也命中图回放，图相对 eager 收益明显。
- **TP2 S3 同卡对照（同候选提交 `261b319`）**：TP2 同卡 S3 单轮：I2 **260.63 tok/s**，B2 **276.88**（0.941×），B0 **312.94**（**0.833×**）；三组均 32/32 完成、0 抢占、SLO 78.1%。TTFT/TPOT P95：I2 6.815 s/29.21 ms 对 B0 6.740 s/24.63 ms（TTFT +1.1%，TPOT +18.6%），仍落后 B0；TP2 I2 相对 TP1 I2（215.76）约 1.21×，但仍未达到 B0 或 S3 ≥1.20× 放行门槛。

**质量回归（非独立留出集）**：现有离线 harness 子集共 28 题（bfcl-offline 8、longbench-offline 6、ruler-niah 6、tau2-retail-offline 8），B0 与 I2 均 28/28 完成、21/28 判断成功，逐题结果差异 0；本地 24 题工程回归 B0 与 I2 均完成 18/24、成功 9/24（成功率 0.375），逐题 `task_success` 差异 0。这些是既有回归/诊断套件，**不是独立留出集**；因此“独立留出集成功率差单侧 95% 下界 ≥−2pp”未完成验证，不能据此外推放行。

**本地 24 题的证据边界。** [B0 原始结果](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_regression-B0-local24.json)与 [I2 原始结果](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_regression-I2-local24.json)各有 6 道 `file_lookup` 因工具自动选择配置缺失返回 HTTP 400，均未执行工具。两组 `context_lookup` 均为 0/6。两份汇总均无可用 trace。[#44 的 runner](https://github.com/wei0py/MixPrecision/blob/54a51c26330fae76e8930fbd5518b4ffbbe8537b/dataset/harness/run_local_agent_baseline.py#L92-L104)没有显式发送精度，[后端缺省取 BF16](https://github.com/wei0py/vllm-ascend/blob/261b319d429fca6dba8d096eda55c68221251c8e/vllm_ascend/core/mixed_kv_scheduler.py#L17-L26)。需核实实测客户端版本、逐轮参数和执行格式，不能用两组 9/24 判定 INT8 质量等价。保留原始失败记录，修复配置后重新配对回归。

**固定精度放行判定：未通过。** TP1 S3 相对 B0 只有 0.867×、TP2 S3 只有 0.833×（目标 ≥1.20×，且未做至少 6 个独立 ABBA/BAAB 交叉块与单侧 95% 置信下界 >1），TP1 的 TTFT/TPOT P95 和 TP2 的 TPOT P95 退化超门槛，TP2 TTFT P95 +1.1% 在限内；S4/S5 也未相对 B0 领先。B0 使用部署默认异步调度与图回放，MixKV 要求同步调度，两组还存在前缀与框架差异。S3 的 B0 前缀命中为零，需补原生图对照后再归因。结论按 PR #44：保留 BF16 默认，I2 保持默认关闭，不宣称固定精度放行或部署收益。

## 6. 停止原因与未完成项

按 PR #44 停止条件记录：

- **停止原因**：同候选提交 `261b319` 的 TP1 S3 单轮 I2 仅 215.76 tok/s（B0 248.80，0.867×），TP2 S3 为 260.63 tok/s（B0 312.94，0.833×），离 ≥1.20× 目标差约 38%–44%，且 TTFT/TPOT P95 分别退化 6.2%/15.9%（TP2 TPOT +18.6%），均超 ≤5% 门槛；S4/S5 相对 B0 也分别只有 0.861×/0.929×，没有任何场景领先 B0。继续按 ≥1.20× 门槛做 6 个 ABBA/BAAB 交叉块（至少 24 次 S3 计时运行）无法改变结论，故按 PR #44 的“确认无法达到门槛则记录停止原因与未完成项后结束”停止本轮，不再消耗计时资源。
- **未完成项**：
  1. 未做 6 个独立 ABBA/BAAB 交叉块（含 TP1/TP2 S3）及吞吐比单侧 95% 置信下界 >1 的统计验收；单轮与 TP2 结果远低于门槛，不足以替代交叉块。
  2. 未做独立留出集质量数据（当前环境没有现成独立 holdout；现有 28 题离线集与本地 24 题只作回归/诊断，不冒充独立留出集），因此成功率差单侧 95% 下界 ≥−2pp 未验证。
  3. 未对 TP2 I1 的 S3 吞吐单列计时；TP2 正确性/缺图回退、TP2 S3 同候选 B0/B2/I2 对照已测。
  4. 未做 D1/D2/27B/INT4/全长度扫描与沙箱——按本轮 PR #44 范围暂停。
- **交付边界**：vLLM-Ascend `261b319` 的默认关闭固定页原生 INT8 图回放实现（独立图隔离、捕获写入与 BNSD FIA、动态页表/长度、TP 全组缺图回退、32 请求安全退回 eager）及 CPU 66 passed、TP1/TP2 正确性/回退/页内容/逐 rank/HCCL 顺序证据均已完成；vLLM 核心未改；固定精度放行未通过，保持 BF16 默认与 I2 默认关闭。

## 7. 复现

服务启动示例（每个场景换端口与窗口；`gpu_memory_utilization=0.75`）：

```bash
cd MixPrecision
# 启动配置见本报告第 1 节；核心 additional_config：
# {"mixed_kv_cache_config":{"enabled":true,"graph_decode":true,
#   "native_int8_decode":true,"native_int8_graph":true,
#   "native_int8_calibration_file":"<fixed-calibration.json>",
#   "split_mixed_layout":false,"trace":false}}
python3 dataset/run_eval.py --suite kv-eval --model Qwen3.5-4B \
  --snapshot Qwen3.5-4B-config-ddc63e1c --hardware 910B4-32GiB-gpu_mem0.75 \
  --tp 1 --build vllm-08bdd90/ascend-261b319/CANN-9.3.0.P253 \
  --config '<startup flags>' --base-url http://127.0.0.1:18210 \
  --tag I2-S3 --policy int8 --seed 910 --warmup 1 \
  --contexts 16384 --output-tokens 1024 --concurrency 8 \
  --max-model-len 17408 --count 32 --output S3-I2.json
```

CPU 单测：

```bash
cd vllm-ascend
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/attention/test_mixed_kv*.py
```

## 8. 原始数据

- [同候选 `261b319` 五点复验结果与 compare 目录](raw/2026-12-30_pr44-fixed-int8-4b/)
- [页内容与逐 rank 对照 TP1](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_pr44-i2-state-tp1.json)、[TP2](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_pr44-i2-state-tp2.json)
- [TP2 I2 图回放 HCCL 顺序与探针 trace](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_pr44-i2-hccl-order.json)
- [质量回归汇总（非独立留出集）](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_regression-summary.json)
- [图回放 trace 摘要](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_pr44-int8-graph-trace-summary.json)
- [稳定 token 对照 I1](raw/2026-12-30_pr44-fixed-int8-4b/stable-I1.json)、[I2](raw/2026-12-30_pr44-fixed-int8-4b/stable-I2.json)、[负向缺图回退](raw/2026-12-30_pr44-fixed-int8-4b/stable-I2-neg.json)
