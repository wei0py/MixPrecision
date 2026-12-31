# PR #44 最后一轮｜联合基线 `df2e83b`：TP2 安全、TP1/TP2 异步 S3、关键路径画像与 16K 质量

日期：2026-12-31。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的 60-A / 60-B / 60-C / 60-Q 任务单（[执行单](2026-12-31_mixkv-final-int8.md)）。

**结论：唯一的性能候选按停止条件结束，不进入 ≥6 独立交叉块；未达到 S3 ≥1.20× B0 与延迟门槛，保留 BF16 默认、INT8 关闭，停止 4B 固定页吞吐迭代。** TP2 安全修复、TP1/TP2 异步基线与 16K 质量结果独立交付。

## 1. 联合版本与运行时取证

- vLLM：`08bdd90`（未修改）。
- 开发基线：Ascend `goal/pr57-a-scheduler` `469cd87`（PR [#11](https://github.com/wei0py/vllm-ascend/pull/11)）。
- C 增量：`goal/pr57-c-tp2-sync` `42a82db` → `1b1ebd6` → `101013e` → `3253f7d`（新增 fail-stop 未知共识/取组失败修复；PR [#12](https://github.com/wei0py/vllm-ascend/pull/12)）。
- **联合分支**：`goal/pr60-joint` [`df2e83b`](https://github.com/wei0py/vllm-ascend/commit/df2e83b58148260344f4cdd4c8441326e6dbde85)（PR [#13](https://github.com/wei0py/vllm-ascend/pull/13)），从 `469cd87` cherry-pick C 四个增量，避免重复共同父版。CPU `tests/ut/attention/test_mixed_kv*.py` **73 passed**。
- 运行时记录（[runtime-joint.json](raw/2026-12-31_pr60-final/runtime-joint.json)）：实际加载目录标签 `pr60/vllm-ascend-joint`，HEAD `df2e83b58148260344f4cdd4c8441326e6dbde85`，分支 `goal/pr60-joint`，工作树 clean（0 脏改动），固定校准 SHA256 `bb40fad78001dd68db90e0bd5f724b6fbaa31d169de2097dc6ba8c609d919650`，HardwareProfile `910B4-32GiB`。每个 S3 原始 JSON 的 `meta` 已附加同一 runtime stamp、build `vllm-08bdd90/ascend-df2e83b/CANN-9.3.0.P253` 与启动日志提取的实际生效参数（async/prefix/TP/max_model_len/gpu_mem）。
- 开关与回滚：固定页显式 bf16/int8；`--async-scheduling` 开、prefix 关、auto 拒绝、packed+async 拒绝；去掉 `--async-scheduling` 回同步 `MixedKVScheduler`；禁用 INT8 保持 `native_int8_graph=false`；C 增量可单独回退到 `469cd87`。

## 2. 60-C · TP2 一致性与单侧故障安全

### 代码修复（`3253f7d`，CPU 73 passed）

- `_native_c8_graph_all_ranks_ok` 明确区分：TP1 本地决策；TP>1 取组失败**禁止**返回 local_ok，直接 `RuntimeError` 终止 rebuild；成功 collective 且和值 < world（全组/部分明确缺图）才全组一致回退同精度 eager；通信异常/结果不明不做本地继续。
- 为未知结果加持久 watchdog 线程：默认超时 30s，可由 `VLLM_ASCEND_NATIVE_C8_SYNC_TIMEOUT_S` 配置；超时调用 `os._exit(86)` 终止 worker 供重建，不允许单 rank 继续或无限等待。保留每步动态协调和持久 flag 缓冲（`101013e`）。
- 复用精确目标描述符预检（`42a82db`）与逐 rank `native_c8_precheck`/`native_c8_sync` trace。

### 隔离进程 + 超时验证（联合版 `df2e83b`）

1. **单 rank 缺目标图与 3→4 补齐**：rank1 仅缺 c4 图形（`MISSING_TARGET_TP_RANK=1 REQS=4`），其他形状有效；batch3 经 padding 选 (4,4,1) 与 batch4 相同，两 rank 均 15/15 明确回退（rank0 `supported=true, peer=false -> native_c8_graph_peer_unavailable`；rank1 `supported=false -> native_c8_graph_unavailable`）；batch1 与 batch8 仍 15/15 和 13/13 图回放（batch8 开始有 1 个 c4 初始批次回退、2 个 prefill）。客户端 warm1 1/1、batch1 1/1、batch3 3/3、batch4 4/4、batch8 8/8 全部成功，两 rank 描述符/决策逐项一致。
2. **单侧异常**：`SYNC_FAIL_ONCE=1 SYNC_FAIL_TP_RANK=1 NATIVE_C8_SYNC_TIMEOUT_S=3`。rank1 在 all_reduce 前抛 `RuntimeError: injected peer coordination failure`（日志 2 条栈）；rank0 3 秒后 watchdog 记录 `Native INT8 graph TP coordination timeout/unknown (TP coordination exceeded 3.0s); terminating worker for rebuild` 并退出。服务在 4 秒内死亡（health=000、PID 消失），首个请求 HTTP 500；**没有任何 rank 继续本地决策或图回放**。
3. **恢复后首批**：重启干净服务进程后，首批 batch8 8/8、随后 batch3 3/3 全部成功；两 rank 各 35 条 decode 记录：32 次图回放 + 3 次 prefill，0 通信错误；预检决策两 rank 完全一致；输出 token 序列与崩溃前同负载运行逐请求完全一致（`tokens_equal_to_pre_crash_run=true`）。
4. **页/输出/序列对齐**：联合版 TP1 直接状态对照 192/192 KV 张量逐元素一致（页表 12/12、scale 384/384、fixed 64/64）；联合版 TP2 直接状态对照两 rank 各 384 个张量共 **384/384** 逐元素一致（128 层-用例、scale 768/768、fixed 128/128、block table 24/24、pages_ready 128/128）。TP2 探针对照父版输出 token 与 HCCL 序列一致结果见下节。
5. **TP2 HCCL 顺序 / 输出**：联合版 TP2 I2A 32-token 探针两 rank 各 2143 个 `hcom_*` 事件（2111 allReduce + 32 allGather），canonical/exact SHA256 彼此一致且与父版同步探针完全一致（`e26ef6da...` / `b8a6a34e...`），`count=1` FP32 all-reduce 为 0；输出 32-token 序列与父版一致。

### 联合版 TP2 异步 S3（trace/profiler 关，NPU2+3，同卡同轮）

| 组别 | tok/s | 相对 B0 | TTFT P95 s | TPOT P95 ms | E2E P95 s | 完成 | 抢占 | KVpeak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 318.22 | 1.000 | 6.177 | 24.16 | 30.85 | 32/32 | 0 | 0.170 |
| B2A | 324.05 | 1.018 | 6.028 | 24.65 | 31.23 | 32/32 | 0 | 0.170 |
| I2A | **285.24** | **0.896** | 6.375 | 26.61 | 33.32 | 32/32 | 0 | 0.170 |

TP2 I2A 对 B2A 为 0.880×；TTFT +3.2%（≤5%），TPOT **+10.1%**（超 5%），吞吐离 1.20× B0 更远。**安全通过，性能失败；按规则不进入六块重复。**

## 3. 60-A · 联合版 TP1 探针与 S3 基线

- **短探针（联合版 I2A，NPU1，trace 开，收紧 KV 1.9GB）**：串行 4 例均返回 32 token；复用 3 次均 32 token；8 并发全部 32 token；流式取消读取 1 个 chunk 后断开，随后新请求成功（0.586 s）。收紧 KV 到 50,539 tokens（最大并发 2.90×）后，4 并发 16K×1024 触发 **`preemptions=1`**、KVpeak `1.000`、waiting_peak 3、running_peak 3，**4/4 完成 1024 tokens**、0 失败、无挂起（wall 42.03 s，97.45 tok/s）。页一致性见 60-C 的 TP1/TP2 直接状态对照。
- **S3（同版 B0/B2A/I2A，同卡同轮，关 trace/profiler）**：

| 组别 | tok/s | 相对 B0 | TTFT P95 s | TPOT P95 ms | 完成 | 抢占 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 248.89 | 1.000 | 7.340 | 30.51 | 32/32 | 0 |
| B2A | 250.72 | 1.007 | 7.195 | 30.36 | 32/32 | 0 |
| I2A | 251.44 | 1.010 | 7.529 | 30.16 | 32/32 | 0 |

- 集成回归对比 #11 单独版本（B0/B2A/I2A 248.68/250.56/251.74）：联合版比值 `1.0008 / 1.0006 / 0.9988`，无集成回退；I2A 相对 B2A +0.29%，相对 B0 +1.02%，TTFT +2.6%、TPOT −1.1%，仍远低于 S3 ≥1.20× B0（目标 298.66 tok/s，需减少整轮时间 **15.81%**）。

## 4. 60-B · 联合版异步 S3 关键路径画像与停止判断

方法：NPU1 上对联合版 B2A/I2A 跑完整 S3（32×16384/1024 c8，trace 开用于真实批次统计；profiler 仅作归因，切片在稳态 decode 4–5 s，计时结论仍以关 trace 的 S3 为准；切换两侧均关 profile 计时）。原始结果见 [B-profile-summary.json](raw/2026-12-31_pr60-final/B-profile-summary.json)。

| 真实批次/切片指标 | B2A | I2A |
| --- | ---: | ---: |
| 全轮 trace 真实 forward：pure decode 图回放 / prefill-only / mixed prefill+decode 回退 | 4950 / 16 / 255 | 4952 / 16 / 253 |
| pure decode batch 分布（主要项） | 8:3864，1:1031，7:15，2–6 各 8 | 8:3866，1:1031，7:15，2–6 各 8 |
| FIA 调用（trace 全轮，8 层/图步） | 39600（8×4950） | 39616（8×4952） |
| profiler 稳态 decode 步数（每步 8 FIA） | 171 | 174 |
| 设备 Computing / Free / Stage（切片 ms） | 4028.02 / 27.02 / 4055.03 | 4040.27 / 28.70 / 4068.97 |
| 设备空闲 Free 占比 | **0.666%** | **0.705%** |
| FIA kernel 占设备 Computing | 26.27%（1058.18 ms） | 20.57%（831.14 ms） |
| FIA 每 decode 步 | 6.19 ms | 4.78 ms |
| 图参数更新 host op（FIA update 次数 / host self） | 1368 / 239.22 ms（1.40 ms/step） | 1392 / 281.74 ms（1.62 ms/step） |
| host self 总时间（切片） | 668.88 ms（3.91 ms/step） | 743.46 ms（4.27 ms/step） |
| 排队/运行峰值（trace 开样本，pressure） | wait 7 / run 8 / preempt 0 | wait 7 / run 8 / preempt 0 |

**关键路径判断**：

- 切片中设备空闲仅 **0.67%–0.71%**；host 侧 3.9–4.3 ms/step（含图参数更新 FIA op 1.4–1.6 ms/step）被异步执行覆盖，未暴露成设备空闲或额外 Step 气泡；graph replay 的 8 层均已是单次直接 BNSD FIA kernel，设备列表中没有可单独删掉的临时 copy/workspace kernel。
- 模型 Matmul 占 I2A 设备 Computing 约 61.5%，GDN/卷积等约 10%+，属精度无关计算；INT8 专属 FIA 共享率 20.6%，但当前已直接读固定页且单次 0.597 ms 低于 B2A 的 0.773 ms；写入/量化额外占比小（前轮 2.52% 同步画像同源，联合切片可见新增 Scatter/Mul/Cast 约 150 ms/4.04 s ≈3.7% 设备，且不能直接归为可消除非重叠）。
- 即使极端假设“设备空闲全消除 (~0.7%) + FIA 理论减半 (~10.3%)”，合计也仅约 11% 整轮时间，仍低于达到 1.20× B0 所需的 **15.81%**；真实明确可消除的非重叠时间上界 <1%。按本轮停止条件第 2/3 条：**停止唯一吞吐候选，不做 ≥6 独立交叉块重复，记录瓶颈，不再追加变体，保留 BF16 默认与 INT8 关闭。**

## 5. 60-Q · 16K 多轮检索与工具回填质量

- **数据**：`dataset/generate_long_context_eval.py` 生成冻结 dev/holdout 各 24 题（2 类 × 3 位置 × 4 变体）：`retrieval_16k`（约 15.7K token 的 920 条记录，prompt 要求按序返回两节点工单号）与 `tool_refill_16k`（880 行约 15.0K token fixture，必须 `read_file` 回填后返回设备校验码）。答案位置各 8 题分布 beginning/middle/end；冻结 SHA256：dev `7a3bc18fcc38d2abf5f37a6733e366ca70a5772e6735a86f59aeffe1e267f14b`，holdout `1a68cbf85bcd57647bea294032e5813341ea109a57a8e0b7e04638759f944783`（manifest 记录 v1 dev 发现的问题与修复）。沿用 #58 runner，评分/重试/最多两轮规则未改，服务用 #58 工具参数；I2A 逐轮传 `int8` 并开 trace 回查实际执行。
- **开发集定位问题**：初版 dev 的 tool_refill 要求两个校验码，expected 拼接逗号字符串不在 fixture 连续子串中，导致 #58 工具题 `required_tool_ok` 失败（B0 12/24，retrieval 12/12、tool 0/12，答案文本其实正确）。按 #58 评分契约将 tool_refill 固定为单目标后重冻 dev/holdout（记录 v1 结果与旧 SHA），**在 dev 上定位问题后锁定联合候选 `df2e83b`**。
- **锁定候选后的结果**（B0 native 不发 xargs；I2A joint int8；trace 开仅用于执行取证，时间不作速度结论）：

| 数据集 | 组别 | 完成 | 成功 | begin/middle/end 成功 | retrieval / tool_refill | I2A 执行 trace |
| --- | --- | ---: | ---: | --- | --- | --- |
| dev | B0 | 24/24 | 24/24 | 8/8, 8/8, 8/8 | 12/12, 12/12 | 无 mixed trace（原生路径） |
| dev | I2A | 24/24 | 24/24 | 8/8, 8/8, 8/8 | 12/12, 12/12 | 36/36 轮匹配，全部实际/执行 `int8`，图回放 588，fallback 0，8 层/8 FIA，无 gather |
| holdout | B0 | 24/24 | 22/24 | 8/8, 7/8, 7/8 | 10/12, 12/12 | 无 mixed trace |
| holdout | I2A | 24/24 | 22/24 | 8/8, 7/8, 7/8 | 10/12, 12/12 | 36/36 轮匹配，全部实际/执行 `int8`，图回放 588，fallback 0，8 层/8 FIA，无 gather |

holdout 两 arm 逐题 0 lost/0 gained，失败同为两道长上下文双目标检索（输出返回重复/错配工单），两端完全一致；holdout n=24 的保守 `lower95pp=-11.735` 仅反映样本量小，不能作为大规模正式放行；dev/holdout 是冻结合成样本，不是真实容器/外部工具 Agent 验收。完整逐轮结果见 [Q-summary.json](raw/2026-12-31_pr60-final/Q-summary.json)。

## 6. 本轮总判定与未完成项

- **性能**：唯一候选联合版 I2A TP1 **251.44 tok/s vs B0 248.89（1.010×）**，TP2 I2A **285.24 vs B0 318.22（0.896×）**；目标 ≥1.20× 与延迟门槛均未达，按停止条件结束 4B 固定页吞吐迭代，不做六块，不启动请求级混精。
- **交付**：联合版 `df2e83b`（A+C，PR #13）TP2 单侧故障 fail-stop/超时重建、缺目标图与 3→4 padding 一致回退、单侧异常恢复后首批、逐 rank 决策与输出对齐、TP1/TP2 页一致性、TP1 抢占重算/取消/复用均通过；60-Q 16K 合成质量 dev/holdout 结果与执行回查完成；保留 BF16 默认、INT8 关闭、异步需显式开启且可回退同步。
- **卡时（近似）**：60-C（含双卡注入/恢复、TP2 S3 18min、HCCL 探针、TP2 页测试）约 75 卡·分；60-A（TP1 S3 16min、短探针/抢占、TP1 页测试双卡）约 27 卡·分；60-B（两 arm S3 profile）约 12 卡·分；60-Q（dev+holdout 双 arm）约 14 卡·分；合计约 128 卡·分（4×910B4）。

## 7. 原始数据

- [运行时取证](raw/2026-12-31_pr60-final/runtime-joint.json)
- 60-A：[汇总](raw/2026-12-31_pr60-final/A-summary.json)、[B0](raw/2026-12-31_pr60-final/A-B0-S3.json)、[B2A](raw/2026-12-31_pr60-final/A-B2A-S3.json)、[I2A](raw/2026-12-31_pr60-final/A-I2A-S3.json)、[短探针/取消/复用](raw/2026-12-31_pr60-final/A-probe.json)、[抢占重算](raw/2026-12-31_pr60-final/A-probe-preempt.json)、[TP1 页对照](raw/2026-12-31_pr60-final/A-state-tp1.json)
- 60-B：[关键路径画像汇总](raw/2026-12-31_pr60-final/B-profile-summary.json)、[B2A trace 运行](raw/2026-12-31_pr60-final/B-B2A-S3-trace.json)、[I2A trace 运行](raw/2026-12-31_pr60-final/B-I2A-S3-trace.json)
- 60-C：[安全/性能汇总](raw/2026-12-31_pr60-final/C-summary.json)、[缺 c4 形状注入](raw/2026-12-31_pr60-final/C-missing-target-c4.json)、[单侧失败](raw/2026-12-31_pr60-final/C-onesided-first.json)、[恢复首批](raw/2026-12-31_pr60-final/C-recover.json)、[TP2 页对照](raw/2026-12-31_pr60-final/C-state-tp2.json)、[HCCL 顺序](raw/2026-12-31_pr60-final/C-hccl-summary.json)、[HCCL trace/输出](raw/2026-12-31_pr60-final/C-hccl-trace.json)、TP2 S3 [B0](raw/2026-12-31_pr60-final/C-B0-S3.json)/[B2A](raw/2026-12-31_pr60-final/C-B2A-S3.json)/[I2A](raw/2026-12-31_pr60-final/C-I2A-S3.json)
- 60-Q：[汇总](raw/2026-12-31_pr60-final/Q-summary.json)、[数据 manifest](raw/2026-12-31_pr60-final/Q-dataset-manifest.json)、[dev B0](raw/2026-12-31_pr60-final/Q-q60-dev-B0.json)/[dev I2A](raw/2026-12-31_pr60-final/Q-q60-dev-I2A.json)、[holdout B0](raw/2026-12-31_pr60-final/Q-q60-holdout-B0.json)/[holdout I2A](raw/2026-12-31_pr60-final/Q-q60-holdout-I2A.json)、[初版 dev 问题](raw/2026-12-31_pr60-final/Q-q60-dev-v1-B0.json)
