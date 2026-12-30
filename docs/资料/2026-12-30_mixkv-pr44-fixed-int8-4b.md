# PR #44 固定页 INT8 4B 复验与固定页 INT8 图回放

日期：2026-12-30。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 本轮执行单：先复验 Qwen3.5-4B 固定页 INT8 的现版 B0/B1/B2/I1，同时在 Ascend #8 `52cb41c` 上开发默认关闭的固定页 INT8 图开关 I2。

## 1. 版本与环境

| 项 | 值 |
| --- | --- |
| vLLM | `wei0py/vllm` `mixkv/v0.35.0-int4` [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（未修改） |
| vLLM-Ascend 基线 | `goal/pr44-int8-baseline`（固定 `52cb41c`，PR [#8](https://github.com/wei0py/vllm-ascend/pull/8)） |
| vLLM-Ascend I2 候选 | 分支 `goal/pr44-tp2-int8` `261b319`（基于 `52cb41c`，已推送远端），默认关闭 `native_int8_graph` |
| 模型 | Qwen3.5-4B，BF16 权重与激活，`config.json` SHA256 `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` |
| 固定校准 | 冻结 JSON，快照与 `config.json` 绑定；8 个全注意力层，全局 4 KV heads × head_dim 256，scale 公式 `1.25/127` |
| 环境 | Ascend 910B4（32 GiB）×4，CANN 9.3.0.P253，torch / torch_npu 2.13.0，Python 3.12.13 |
| 服务设置 | `--dtype bfloat16 --kv-cache-dtype auto --no-async-scheduling --no-enable-prefix-caching --max-num-seqs 32 --gpu-memory-utilization 0.72`（B0 使用部署默认异步/前缀；各对照同卡、同窗口、同预算） |
| 场景窗口 | S1/S2/S3/S4 `max_model_len=17408`；S5 `max_model_len=33792`；trace/profiler 计时关闭 |

## 2. 现版复验（B0 / B1 / B2 / I1）

`dataset/run_eval.py --suite kv-eval` 五个固定场景，每组等量预热 1 条，计时关闭 trace/profiler。B0 为原生 BF16 图部署默认；B1 为关闭 MixKV 的 BF16 eager；B2 为 MixKV 固定页 BF16 图；I1 为 A1 固定页原生 INT8 eager（固定校准，`native_int8_decode=true`，A2/D1 关闭）。

五个场景均为单轮初筛，每个场景 32/32 或 64/64 完成、0 失败；所有对照在相同卡、相同窗口与相同显存预算下运行。`相对 B0` 为整轮输出 tok/s 之比。S4 在 c16 下 32 条请求分两波运行，wait_peak=15、无抢占；S1 在 c32 下触发抢占与排队，按容量/退图场景单列。S5 的 SLO 为 0 是因为默认联合阈值要求 TTFT ≤2 s，32K 输入预填充/等待使 TTFT P95 约 16.6–17.3 s；吞吐、TTFT/TPOT 单独列出，S5 主要用于长度对照。

| 场景 | 组别 | 完成 | 失败 | 输出 tok/s | 相对 B0 | TTFT P95 s | TPOT P95 ms | E2E P95 s | SLO% | 抢占 | KVpeak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | B0 | 64/64 | 0 | 304.76 | 1.000 | 71.238 | 70.90 | 126.05 | 1.6% | 9 | 0.995 |
| S1 | B1 | 64/64 | 0 | 154.83 | 0.508 | 113.224 | 110.89 | 211.25 | 1.6% | 3 | 1.000 |
| S1 | B2 | 64/64 | 0 | 213.23 | 0.700 | 102.419 | 85.15 | 189.15 | 1.6% | 3 | 1.000 |
| S1 | I1 | 64/64 | 0 | 168.56 | 0.553 | 112.082 | 94.60 | 208.83 | 1.6% | 3 | 1.000 |
| S1 | I2 | 64/64 | 0 | 211.14 | 0.693 | 103.728 | 85.89 | 191.31 | 1.6% | 3 | 1.000 |
| S2 | B0 | 4/4 | 0 | 58.92 | 1.000 | 1.236 | 15.80 | 17.40 | 100.0% | 0 | 0.064 |
| S2 | B1 | 4/4 | 0 | 12.68 | 0.215 | 1.217 | 78.22 | 81.22 | 100.0% | 0 | 0.054 |
| S2 | B2 | 4/4 | 0 | 46.34 | 0.786 | 1.232 | 20.65 | 22.36 | 100.0% | 0 | 0.054 |
| S2 | I1 | 4/4 | 0 | 13.35 | 0.227 | 1.242 | 74.22 | 77.16 | 100.0% | 0 | 0.054 |
| S2 | I2 | 4/4 | 0 | 45.29 | 0.769 | 1.252 | 20.91 | 22.63 | 100.0% | 0 | 0.054 |
| S3 | B0 | 32/32 | 0 | 248.60 | 1.000 | 7.438 | 30.52 | 38.35 | 78.1% | 0 | 0.475 |
| S3 | B1 | 32/32 | 0 | 94.08 | 0.378 | 7.588 | 83.06 | 92.56 | 78.1% | 0 | 0.429 |
| S3 | B2 | 32/32 | 0 | 213.50 | 0.859 | 7.660 | 35.82 | 44.19 | 78.1% | 0 | 0.430 |
| S3 | I1 | 32/32 | 0 | 91.93 | 0.370 | 7.797 | 84.72 | 93.86 | 78.1% | 0 | 0.430 |
| S3 | I2 | 32/32 | 0 | 214.17 | 0.861 | 7.809 | 35.64 | 44.12 | 78.1% | 0 | 0.430 |
| S4 | B0 | 32/32 | 0 | 316.30 | 1.000 | 17.434 | 47.75 | 66.26 | 53.1% | 0 | 0.939 |
| S4 | B1 | 32/32 | 0 | 163.22 | 0.516 | 17.927 | 90.91 | 110.93 | 53.1% | 0 | 0.858 |
| S4 | B2 | 32/32 | 0 | 282.89 | 0.894 | 18.018 | 53.69 | 72.93 | 53.1% | 0 | 0.860 |
| S4 | I1 | 32/32 | 0 | 166.03 | 0.525 | 18.376 | 91.20 | 111.68 | 53.1% | 0 | 0.860 |
| S4 | I2 | 32/32 | 0 | 270.81 | 0.856 | 18.481 | 56.19 | 75.95 | 53.1% | 0 | 0.860 |
| S5 | B0 | 32/32 | 0 | 164.08 | 1.000 | 16.605 | 45.34 | 62.48 | 0.0% | 0 | 0.818 |
| S5 | B1 | 32/32 | 0 | 88.95 | 0.542 | 16.757 | 85.17 | 103.10 | 0.0% | 0 | 0.776 |
| S5 | B2 | 32/32 | 0 | 149.09 | 0.909 | 16.874 | 50.10 | 68.04 | 0.0% | 0 | 0.776 |
| S5 | I1 | 32/32 | 0 | 89.30 | 0.544 | 17.290 | 84.98 | 104.22 | 0.0% | 0 | 0.776 |
| S5 | I2 | 32/32 | 0 | 152.45 | 0.929 | 17.331 | 48.90 | 67.09 | 0.0% | 0 | 0.775 |

要点：

- 固定页 INT8 eager（I1）在长上下文仅约 B0 的 37%–55%；与 B1 接近（S3 91.93 vs 94.08，S5 89.30 vs 88.95），B2 图回放为 0.86–0.91× B0。
- 场景长度、窗口与显存预算：S1/S2/S3/S4 为 16,384 入 / 1,024 出，S5 为 32,768 入 / 1,024 出；S3 主验收目标为 I2 相对 B0 ≥1.20×，单轮未达到（见第 5 节）。


## 3. I2 固定页原生 INT8 图回放

改动在 vLLM-Ascend 分支 `goal/pr44-tp2-int8` `261b319`，vLLM 核心未改。默认关闭，可单独回退：

- **开关与隔离**：`mixed_kv_cache_config.native_int8_graph` 默认 false，要求同时启用 `graph_decode` 与 `native_int8_decode`。`ModelAclGraphManager` 为 BF16 与 INT8 维护独立图字典 `native_c8_graphs`/`native_c8_graph_info`，按同一图描述符独立索引，禁止复用 BF16 图；关闭新开关仍保留 P1 和 A1 eager。
- **捕获与任务校验**：BF16 捕获完成后，仅在固定校准可用、8 个全注意力层页面与静态 scale 就绪时，对纯单 token decode 的图描述符再捕获一套 INT8 图。首版实际覆盖请求批次 `[1, 2, 4, 8, 16]`，>16 明确回退 eager（`request_count_exceeds_c16`）。每层同时捕获静态 scale 的 INT8 ND 页写入和 BNSD FIA；捕获任务记录层集合、写入调用和 FIA 任务数，与运行时 `expected_attention_layers` 逐项校验，格式/层数/任务数缺失或错配在选图阶段拒绝。
- **动态参数**：INT8 写入使用持久 slot-mapping 缓冲区的固定形状 PyTorch 图算子；BNSD FIA 通过 `UpdatableGraph` 的 `NativeC8GraphParamProvider` 在每步更新 `actual_seq_lengths_kv` 与 kernel block table。标签为 padding 的行（`PAD_SLOT_ID=-1`）写入保留 null page 0，不覆盖真实请求页。
- **执行前全组回退**：纯 INT8 decode 候选在 `gather_batch_req_state` 同时核对本地请求驻留布局为 `native`、无迁移、已捕获图有效；TP>1 时用 1 元素 FP32 all-reduce 汇总群内可用性，任一 rank 缺图或参数无效时全组回退 A1 eager，不会单 rank 独自走图。`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH{,_TP_RANK}` 用于故障注入测试。
- **trace**：新增 `graph_format` 与 `native_c8_graph_layers`；成功回放时记录 `graph_replayed=true`、`executed_formats={"int8":8}`、`fia_calls=8`、`native_c8_layers=8`、`native_c8_history_gathers=0`、`native_c8_direct_coverage=1.0`。这些计数来自捕获任务清单校验后的图标识，不冒充逐层 Python eager 执行。

## 4. 正确性、回退与故障注入

本次实现与实机验证覆盖：

- **CPU 单测**：`tests/ut/attention/test_mixed_kv*.py` **66 passed**（含新增 `test_mixed_kv_native_c8_graph.py`：开关依赖、动态参数 provider、图写入与参考页比对、缺图/布局/peer 回退判定）。
- **TP1 稳定 token 对照**（I2 vs I1，同固定校准与同 scale）：串行跨页边界 `127/128/129/639/640/641`、长请求 4096 入 24 出，以及相同提示词并发 2/4/8/16 请求，逐题贪心 token **0 差异**；全部请求均完成（`stable-I1.json` / `stable-I2.json`）。I1 在同输入同并发重复运行时自身也有 1–2 条并发请求的 token 漂移（batching/顺序数值差异），因此并发用例另用相同提示词与稳定串行用例复核，不把基线的批内漂移记成图回放错误。
- **TP1 trace 与执行路径**：正常运行 `mixed_kv_forward` 共 221 条真实记录：**197 条 graph_replayed=true**，全部 `graph_format=int8`、`attention_layers=8`、`executed_formats={"int8":8}`、`fia_calls=8`、`native_c8_layers=8`、`native_c8_decode_layers=8`、`native_c8_history_gathers=0`、`native_c8_direct_coverage=1.0`；其余 24 条为 prefill（预期 eager）。同一批请求在 I1 的 309 条记录全部 `graph_replayed=false`、`graph_decode_disabled`，`native_c8_decode_layers=8`，无历史 gather。完整 5 场景脚本批次还覆盖了 32 请求（`batch32` 32/32 完成）：17–32 实际解码批次均记录 `request_count_exceeds_c16` 回退，≤16 批次照常图回放（`smoke-I2.torch` trace 摘要：387 条图回放、55 条 prefill、10 条 `request_count_exceeds_c16`）。
- **负例：缺图/任务校验失败回退**：TP1 注入 `VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH=1` 后，197 条解码记录全部 `graph_replayed=false`、`graph_fallback_reason=native_c8_graph_unavailable`，同时仍执行 8 层 native decode（8 FIA、无 gather）；串行边界/长请求与 I1 逐 token 一致，无崩溃（`stable-I2-neg.json`）。
- **TP2 双卡正确性与全组回退**：在 NPU 组 TP=2 上，两 rank 均完成 8 层固定校准加载并各自捕获 `[1,2,4,8,16]` 图；正常运行时两 rank 各 **197 条图回放**（层数 8、FIA 8、无历史 gather、direct coverage 1.0），prefill 48 条（每 rank 24）。串行跨页边界、长请求、same4/same16 与 I1 TP2 eager 逐 token 一致；same2/same8 的差异与 I1 基线自身的并发批内漂移一致。注入仅 rank 1 缺图（`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH_TP_RANK=1`）后，两 rank 各 197 条解码均 **0 图回放**：rank 1 记录 `native_c8_graph_unavailable`，rank 0 记录 `native_c8_graph_peer_unavailable`，两 rank 一致走 A1 eager（8 层 native decode）且无挂起/重复 token，串行用例与 TP2 I1 逐 token 一致（`tp2-stable-*.json`）。

## 5. 候选复验与 I2 结果

I2 在五个场景的单轮结果已并入第 2 节总表（`I2-*` 行）。与同模式 BF16 及同精度 eager 的对照：

- **S3 主验收（16K c8，32 请求）**：I2 **214.17 tok/s**，B2 **213.50**（1.003×），I1 **91.93**（**2.33×**，图回放收益），B0 **248.60**（**0.861×**）。相对 B0 的目标 ≥1.20×（约 298 tok/s）未达到；TTFT P95 7.809 vs 7.438（+5.0%），TPOT P95 35.64 vs 30.52 ms（+16.7%，退化超 5%）。
- **S4（16K c16）**：I2 270.81，B2 282.89（0.957×），I1 166.03（1.63×），B0 316.30（0.856×）。
- **S5（32K c8）**：I2 152.45，B2 149.09（1.023×，单轮小幅领先但未达显著），I1 89.30（1.71×），B0 164.08（0.929×）；相对 B0 仍落后。
- **S1（16K c32）**：I2 211.14，B2 213.23（0.990×），I1 168.56（1.25×），B0 304.76（0.693×）；64/64 完成，发生排队/抢占，I2 网格与 B2 接近。
- **S2（16K c1）**：I2 45.29，B2 46.34，I1 13.35（3.39×），B0 58.92（0.769×）；单请求也命中图回放，图相对 eager 收益明显。
- **TP2 S3 对照**：TP2 同卡 S3 单轮：I2 260.00 tok/s，B2 277.22（0.938×），B0 319.62（0.813×）；32/32 完成、0 抢占，TTFT/TPOT P95 6.854 s/29.31 ms 对 B0 7.283 s/24.38 ms（TPOT +20.2%）。TP2 相对 TP1 B0 更快（319.62 vs 248.60），I2 仍未追上 B0，且相对 I1 TP2 的图收益未另测（TP2 正确性/回退已测）。

**固定精度放行判定：未通过。** S3 相对 B0 只有 0.861×（目标 ≥1.20×，且未做至少 6 个独立 ABBA/BAAB 交叉块与单侧 95% 置信下界 >1），TTFT/TPOT P95 相对 B0 均退化超门槛；S4/S5 也未相对 B0 领先。B0 使用部署默认异步调度与图回放，MixKV 要求同步调度，这是 B0 与 B2/I2 差距的主要来源之一。结论按 PR #44：保留 BF16 默认，I2 保持默认关闭，不宣称固定精度放行或部署收益。

## 6. 结论与未完成项

- **交付**：vLLM-Ascend `goal/pr44-tp2-int8` `261b319` 已实现默认关闭的固定页原生 INT8 图回放（TP1/TP2），独立图隔离、捕获写入与 BNSD FIA、动态页表/长度更新、TP 全组缺图回退、32 请求安全退回 eager；CPU 66 项单测与 910B4 TP1/TP2 正确性/回退验证完成。vLLM 核心未改。
- **未通过**：PR #44 的“固定精度放行”门槛（S3 相对 B0 ≥1.20×、6 交叉块下界 >1、延迟 P95 退化 ≤5%、TP2 S3 同卡对照、独立留出集质量差下界 ≥−2pp）未达成；本轮只做单轮初筛，不替代 6 交叉块和独立留出集验收。S4/S5 相对 B0 均落后；S5 仅相对 B2 单轮 +2.3%。
- **边界**：本轮没有做 TP2 下 I2/B0 的成对性能门禁、没有做每条请求页内容/每 rank 物理页逐字节对照（已有 CPU 写入参考单测与 trace 直接覆盖），也没有跑 D2、27B、INT4、A2 和沙箱。所有原始结果和脚本参数在 raw 目录，后续可在候选冻结后补 6 交叉块与 TP2 同卡 S3 对照。

## 7. 复现

服务启动示例（每个场景换端口与窗口）：

```bash
cd MixPrecision
python3 - <<'PY'
# 启动配置见本报告第 1 节；核心 additional_config：
# {"mixed_kv_cache_config":{"enabled":true,"graph_decode":true,
#   "native_int8_decode":true,"native_int8_graph":true,
#   "native_int8_calibration_file":"<fixed-calibration.json>",
#   "split_mixed_layout":false,"trace":false}}
PY
python3 dataset/run_eval.py --suite kv-eval --model Qwen3.5-4B \
  --snapshot Qwen3.5-4B-config-ddc63e1c --hardware 910B4-32GiB-gpu_mem0.72 \
  --tp 1 --build vllm-08bdd90/ascend-52cb41c/CANN-9.3.0.P253 \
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

- [固定页 INT8 5 场景对照目录](raw/2026-12-30_pr44-fixed-int8-4b/)
- [图回放 trace 摘要](raw/2026-12-30_pr44-fixed-int8-4b/2026-12-30_pr44-int8-graph-trace-summary.json)
- [稳定 token 对照 I1](raw/2026-12-30_pr44-fixed-int8-4b/stable-I1.json)、[I2](raw/2026-12-30_pr44-fixed-int8-4b/stable-I2.json)、[负向缺图回退](raw/2026-12-30_pr44-fixed-int8-4b/stable-I2-neg.json)
