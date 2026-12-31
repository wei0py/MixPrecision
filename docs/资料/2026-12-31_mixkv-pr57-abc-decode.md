# 57-A / 57-B / 57-C：4B S3 解码归属、INT8 写入画像与 TP2 图一致性

日期：2026-12-31。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的 57-A、57-B、57-C 三项执行单。统一基线：vLLM `08bdd90`，vLLM-Ascend 候选父版 [`261b319`](https://github.com/wei0py/vllm-ascend/commit/261b319d429fca6dba8d096eda55c68221251c8e)（PR #10），Qwen3.5-4B，910B4；正式性能点统一为 S3 16K 入 / 1024 出 / c8 / 32 请求 / 预热 1 / window 17408 / `max_num_seqs=32` / `gpu_memory_utilization=0.75` / trace 与 profiler 关闭。所有实测均保留 32/32 完成、0 失败。

## 1. 57-A · 调度与公共路径（NPU 0）

分支 `goal/pr57-a-scheduler` 提交 [`469cd87`](https://github.com/wei0py/vllm-ascend/commit/469cd87d5cc094ce155311ae8ea1ea7a869a6115)（基于 `261b319`，PR [#11](https://github.com/wei0py/vllm-ascend/pull/11)）。只改插件调度路径：

- 固定页（非 packed）MixedKV 在显式单精度、无迁移语义下允许原生 `--async-scheduling`；新增 `AsyncMixedKVScheduler(MixedKVScheduler, AsyncScheduler)`，沿用 AsyncScheduler 的占位符/在途批次机制；
- packed 页面仍要求 `--no-async-scheduling`（校验未删除）；prefix caching 仍要求关闭；`kv_cache_precision=auto` 在异步 MixedKV 下明确拒绝并提示使用 `--no-async-scheduling` 回退同步调度；
- 回滚方法：去掉 `--async-scheduling`（或加 `--no-async-scheduling`）即回退原同步 `MixedKVScheduler`；
- CPU 单测：`tests/ut/attention/test_mixed_kv*.py` **67 passed**。

### 原生图逐项切换归因（同卡同轮 S3）

| 组别 | 实际配置（启动日志核对） | 输出 tok/s | 相对 B0 | TTFT P95 s | TPOT P95 ms | 完成 | 抢占 | KVpeak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 原生 BF16 图，prefix 开，async 开（默认） | 248.68 | 1.000 | 7.383 | 30.53 | 32/32 | 0 | 0.477 |
| P0 | 原生 BF16 图，prefix 关，async 开 | 251.01 | 1.009 | 7.201 | 30.30 | 32/32 | 0 | 0.430 |
| R0 | 原生 BF16 图，prefix 关，async 关 | 213.87 | 0.860 | 7.647 | 35.76 | 32/32 | 0 | 0.430 |
| B2 | MixKV 固定页 BF16 图，prefix 关，async 关 | 214.34 | 0.862 | 7.580 | 35.66 | 32/32 | 0 | 0.429 |
| I2 | MixKV 固定页 INT8 图，prefix 关，async 关 | 214.10 | 0.861 | 7.824 | 35.64 | 32/32 | 0 | 0.429 |
| **B2A** | MixKV 固定页 BF16 图，prefix 关，async **开** | **250.56** | **1.008** | 7.172 | 30.40 | 32/32 | 0 | 0.430 |
| **I2A** | MixKV 固定页 INT8 图，prefix 关，async **开** | **251.74** | **1.012** | 7.467 | 30.13 | 32/32 | 0 | 0.430 |

归因结论：prefix 关闭对原生图基本无损（P0/B0 1.009×）；关闭异步调度单独造成约 14% 损失（R0/B0 0.860×）；同步 B2 与 R0 基本相等（214.34 对 213.87，1.002×），I2 对 B2 也基本相等（0.999×）；恢复异步后 B2A/B0 = **1.008×**、I2A/B0 = **1.012×**，达到 B2/B0 ≥0.95 的归因阶段目标。与上一轮 TP1 I2/B0 0.867× 相比，约 14% 的差距来自同步/异步调度，而不是注意力量化写入或 FIA。

### 分段/在途/取消/复用核对

- B2A 与 B2（同步）对 4 条串行贪心请求（128/384/640/1024 输入，32 出）逐 token 完全一致；8 并发请求全部返回 32 token；流式取消请求读取 1 个 chunk 后断开，trace 显示该请求在 3 个 decode 步后停止，随后新请求正常完成（0.564 s）。
- B2A 开 trace 的 32 并发短压（16K 入 / 32 出 / concurrency 32）：32/32 完成、0 失败、waiting_peak 31、running_peak 5、KVpeak 0.251；验证了排队、在途批次与 slot 复用路径。该短压未触发抢占（KVpeak 未到压力线），所以本轮**未观察到抢占重算**，记录为边界。trace 共 525 条真实记录：251 条纯 decode 全部 graph_replayed=true（decode-only forward 均值 7.08 ms、最大 16.95 ms），251 条 prefill+decode 混批与 23 条纯 prefill 按预期 `graph_fallback_reason=prefill` 回退 eager；decode 批次分布 `{1:197, 2:8, 3:8, 4:8, 7:1, 8:29}`。
- 限制：A 的异步调度只在 TP1 实测；TP2 异步组合未单列，C 的 TP2 验证仍在同步路径下完成。未观察到抢占，不声称抢占路径已实测通过；自动降档 `auto` 按设计拒绝并回退同步配置。

**57-A 判定**：阶段目标达成（B2A/B0 1.008×，B2 相对 B0 从 0.862 恢复到 1.008；I2A 1.012×）。单轮不作为 ≥1.20× 或 6 交叉块发布验收。

## 2. 57-B · INT8 写入与读取画像（NPU 1）

分支 `goal/pr57-b-int8-path` 基于 `261b319`，本轮**未保留候选代码改动**（按停止条件提交瓶颈证据）。方法：同卡同配置（FULL_DECODE_ONLY、sync、prefix 关、trace 关）用 torch_npu profiler 跑 8 并发 4096 入 / 64 出；B2 显式 `bf16`，I2 显式 `int8`，相同编译/捕获/调度。

| 指标（device profiler，同一工作负载） | B2 | I2 | I2−B2 |
| --- | ---: | ---: | ---: |
| 设备 kernel 总时间 ms | 3311.48 | 3370.92 | +59.44（+1.80%） |
| kernel 数 | 47668 | 55483 | +7815 |
| 请求墙钟均值 s（profile 下） | 3.916 | 4.051 | +0.135 |
| FIA kernel 时间 / 次数 | 199.59 ms / 640 | 184.88 ms / 760 | −14.71 ms；单次 0.312→0.243 ms |
| 图内 INT8 写入相关 kernel | （BF16 scatter 5.14 ms/640） | 见下 | — |
| host self 总时间 ms（operator_details） | 2160.54 | 2379.80 | +219.26 |

I2 的 INT8 专属写入分解（8 层 × 63 decode 步 = 504 层步；每层步 2 次 K/V 写入，共 1008 次）：

| kernel | 次数 | 设备时间 ms | 说明 |
| --- | ---: | ---: | --- |
| `ScatterUpdate`（index_copy_） | 1008 | 36.05 | K/V 两次写入，36.05 ms |
| 额外 `aclnnInplaceCopy_Cast` | +2571 | 6.41 | 浮点转换/`to(int8)` |
| 额外 `aclnnMul` | +1008 | 4.63 | 乘静态 scale |
| `aclnnAdd` | 1008 | 5.64 | 加 offset |
| `aclnnClamp` | 1008 | 3.73 | 截断到 [-128,127] |
| `aclnnRound` | 1008 | 2.12 | 舍入 |
| `aclnnClampMin` | 504 | 1.45 | 下界截断 |
| **decode 图内写入小计** | — | **64.38** | 约 **0.128 ms/层步** |
| `_c8_nd_quant_scatter` | 136 | 20.40 | prefill 量化写入 |
| **写入合计** | — | **84.78** | 占 I2 设备总时间 **2.52%** |

图参数刷新在 `UpdatableGraph` 的 update stream 上按 8 个层任务执行（捕获任务数 8 与 8 层匹配），不产生单独命名的设备 kernel；`operator_details` 显示 I2 host self 总量比 B2 多 219 ms（含 prefill/attention host 路径差异），远小于设备总时间的量级。目标路径仍为 8 层真实写入 + 8 次 FIA、无历史 gather，页内容与同校准 I1 参考的逐页/逐 rank 对照在 `261b319` 已通过（TP1 192/192、TP2 384/384 张量逐元素一致），本分支未改 attention 代码，故该对照继续有效。

**停止判断**：即使把全部 INT8 图内写入与 prefill 量化设备开销归零，最多也只能缩短 I2 约 **2.52%**，而 TP1 达到 1.20× B0 需缩短整轮约 27.7%、TP2 需缩短约 30.6%；FIA 单次已比 B2 更快，且 FIA 总计也是更大项。因此按 PR #44 “剩余可优化时间不足以支撑目标则停止该候选”停止 B，不再冒险复用会触发图内非法地址的旧 Triton 写入路径；保持 `261b319` 默认关闭，不提交未验证的优化补丁。

## 3. 57-C · TP2 图一致性与同步（NPU 2、3）

分支 `goal/pr57-c-tp2-sync` 提交 [`42a82db`](https://github.com/wei0py/vllm-ascend/commit/42a82db6cc11393e6df281dc3a00aef53243add3)（基于 `261b319`，PR [#12](https://github.com/wei0py/vllm-ascend/pull/12)）：

- **精确描述符预检**：`_mixed_kv_native_c8_graph_supports` 通过 `ModelAclGraphManager.resolve_target_descriptor(req_count)` 取得与 `dispatch()` 相同的实际目标描述符（含请求数 padding，如 3 请求→c4），只验证该描述符；不再允许“更大形状有效”绕过。`dispatch()` 与预检共享同一 `_select_descriptor`。
- **通信异常 fail-stop**：`_native_c8_graph_all_ranks_ok` 仅在无 TP 组时做单卡本地判断；有 TP 组时 all_reduce/`.item()` 异常抛出 `RuntimeError("Native INT8 graph peer coordination failed")`，不允许按本地结果继续。新增 `native_c8_precheck`、`native_c8_sync` trace 字段记录目标描述符、预检/peer 决策与 all_reduce/`.item()` 耗时。
- **故障注入**：`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISSING_TARGET_TP_RANK/REQS` 只让指定 rank 缺指定形状；`VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_SYNC_FAIL_ONCE` 注入一次通信失败。CPU 单测 `tests/ut/attention/test_mixed_kv*.py` **69 passed**。

### 单 rank 仅缺目标形状、末批与回退决策（TP2 910B4）

注入：rank 1 仅缺 c8 图形，其他形状有效。所有请求完成（warm1 1/1、batch8 8/8、batch4 4/4、末批 batch3 3/3），无挂起。

| 批次 | 实际目标描述符（两 rank） | rank 0 预检/peer/决策 | rank 1 预检/peer/决策 | 图回放 |
| --- | --- | --- | --- | --- |
| warm1 | (num_reqs=1,num_tokens=1,uniform=1) | supported=true / peer=true / replay | 同 rank0 | 各 15/15 |
| batch8 | (8,8,1) 为主 | supported=true / local_ok=true / peer=false → `native_c8_graph_peer_unavailable` | supported=false / local_reason=`native_c8_graph_unavailable` / peer=false → `native_c8_graph_unavailable` | 各 0 图回放（14 步目标形状一致回退 eager；另有 1 步 c4 初始批次回放） |
| batch4 | (4,4,1) | supported=true / peer=true / replay | 同 rank0 | 各 15/15 |
| batch3 末批 | dispatch 选 (4,4,1) 图形 | supported=true / peer=true / replay | 同 rank0 | 各 15/15 |

同步耗时（trace `native_c8_sync`，每 decode step 一次）：rank0 total 均值 0.855 ms（max 2.116 ms，all_reduce 0.457 ms、`.item()` 0.398 ms）；rank1 total 均值 0.957 ms（max 2.517 ms，all_reduce 0.580 ms、`.item()` 0.377 ms）。按 rank 的实际描述符、预检结果和回退决策逐项一致。

### 通信异常用例

注入一次通信失败（两 rank 同时）：两个 worker 均记录 `injected peer coordination failure` → `RuntimeError: Native INT8 graph peer coordination failed`（各 4 条错误栈），`EngineCore encountered a fatal error`，首个请求 HTTP 500；没有 rank 在失败后按本地结果继续（`peer_unavailable` trace 计数 0）。随后停止旧进程并由新服务进程恢复：后续 TP2 正常负载 32/32 完成、HCCL 探针正常回放。**阶段边界**：这是 fail-stop + 进程重启恢复，不是进程内自动恢复；本轮未实现 EngineCore 自动重启，记录为未实现项。

### HCCL 顺序、输出与性能对照（父版 `261b319` vs C）

- 同一 32-token TP2 I2 图回放探针：两 rank 各 **2143** 个 `hcom_*` 事件（2111 allReduce + 32 allGather），canonical 与 exact 序列 SHA256 与父版 `261b319` **完全一致**（canonical `e26ef6da...3020`），`count=1` FP32 all-reduce 均为 0；输出 token 序列与父版完全一致。探针期间每 rank 31/31 条 decode 均 graph_replayed=true，目标描述符均为 (1,1,1)，同步总耗时均值 0.855/0.957 ms。
- TP2 S3 16K c8 单轮：C 分支 I2 **262.63 tok/s**、TPOT P95 **28.98 ms**、TTFT P95 6.781 s（32/32、0 抢占）；父版 `261b319` 同工作负载单轮 I2 260.63 / 29.21 ms（差值在单轮波动内），同轮 TP2 B0 312.94 / 24.63 ms。未做 6 交叉块，不作为正式吞吐放行。
- 页内容/同 scale 输出：C 不改 attention/写入代码；探针输出与父版逐 token 一致，页内容沿用 `261b319` 已有 TP2 384/384 张量逐元素一致对照。同步优化未单独保留：动态布局与图有效性仍需按步全组协调，约 0.9 ms/步的协调开销不足以在未证明静态一致缓存前冒险跳过；本轮先交付一致性修复与阻塞时间证据。

## 4. 卡时与交付

- 57-A：S3 7 点与压力/一致性约 42 卡·分（NPU0）；57-B：两个 profiler 运行约 8 卡·分（NPU1）；57-C：TP2 注入/通信/性能/HCCL 探针约 20 卡·分（NPU2+3 合计卡·分约 40）；57-Q 见独立报告（约 12 卡·分）。均在本机 4×910B4 完成，无其他模型/长度扫描。
- 回滚：A 去掉 `--async-scheduling` 回同步；C 回退到 `261b319` 即恢复旧预检/异常处理；B 无代码改动。默认仍为 BF16，I2 默认关闭，不宣称固定精度 1.20× 放行。

## 5. 原始数据

- [A 汇总](raw/2026-12-31_pr57-abc/A-summary.json)、[A B0](raw/2026-12-31_pr57-abc/A-B0-S3.json)、[P0](raw/2026-12-31_pr57-abc/A-P0-S3.json)、[R0](raw/2026-12-31_pr57-abc/A-R0-S3.json)、[B2](raw/2026-12-31_pr57-abc/A-B2-S3.json)、[I2](raw/2026-12-31_pr57-abc/A-I2-S3.json)、[B2A](raw/2026-12-31_pr57-abc/A-B2A-S3.json)、[I2A](raw/2026-12-31_pr57-abc/A-I2A-S3.json)、[压力](raw/2026-12-31_pr57-abc/A-stress-B2A.json)、[一致性/取消](raw/2026-12-31_pr57-abc/A-parity.json)
- [B profile 汇总](raw/2026-12-31_pr57-abc/B-profile-summary.json)
- [C 汇总](raw/2026-12-31_pr57-abc/C-summary.json)、[缺目标形状注入结果](raw/2026-12-31_pr57-abc/C-missing-target.json)、[通信失败注入结果](raw/2026-12-31_pr57-abc/C-sync-fail-once.json)、[HCCL 顺序](raw/2026-12-31_pr57-abc/C-hccl-summary.json)、[TP2 S3](raw/2026-12-31_pr57-abc/C-I2-S3.json)
- 57-Q 独立报告：[2026-12-31_mixkv-pr57-q-agent-quality.md](2026-12-31_mixkv-pr57-q-agent-quality.md)（PR #58）
