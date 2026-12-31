# 57-B · B2/I2 INT8 写入、参数刷新与 FIA 画像（停止候选证据）

日期：2026-12-31。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的 57-B（NPU 1）。基线父版 vLLM-Ascend [`261b319`](https://github.com/wei0py/vllm-ascend/commit/261b319d429fca6dba8d096eda55c68221251c8e) + vLLM `08bdd90`，Qwen3.5-4B，910B4 TP1。分支 `goal/pr57-b-int8-path` 停在父版 `261b319`，**无候选代码提交**；按 #44 停止条件提交瓶颈证据。本报告与 [57-ABC 报告](https://github.com/wei0py/MixPrecision/blob/goal/pr57-abc/docs/资料/2026-12-31_mixkv-pr57-abc-decode.md) 同源，独立 PR 便于按任务归档。

## 1. 方法

同卡、同服务参数（`FULL_DECODE_ONLY`、同步调度、prefix 关、trace 关、window 17408、`gpu_mem=0.75`、`max_num_seqs=32`）用 torch_npu profiler 抓取 8 并发 × 4096 入 / 64 出：B2 显式 `bf16`，I2 显式 `int8`。解析 `kernel_details.csv`、`operator_details.csv`、`step_trace_time.csv`，并核对目标路径 8 层真实写入与 8 次 FIA、无历史 gather。页内容与同校准 I1 参考的对照沿用父版已有直接状态证据（TP1 192/192、TP2 384/384 有效 token K/V 张量逐元素一致，block table/scale/fixed scales 一致），B 不改 attention 写入代码，故对照保持有效。

## 2. 结果

| 指标（同一工作负载） | B2 | I2 | I2−B2 |
| --- | ---: | ---: | ---: |
| 设备 kernel 总时间 ms | 3311.484 | 3370.923 | +59.439（+1.795%） |
| kernel 数 | 47668 | 55483 | +7815 |
| 请求墙钟均值 s（profile 下） | 3.916 | 4.051 | +0.135 |
| FIA kernel 时间 / 次数 | 199.589 ms / 640 | 184.880 ms / 760 | −14.709 ms；单次 0.312→0.243 ms |
| host self 总时间 ms | 2160.544 | 2379.803 | +219.259 |

I2 专属写入分解（8 层 × 63 decode 步 = 504 层步，每层步 K/V 两次写入 = 1008 次）：

| kernel | 次数 | 设备 ms | 说明 |
| --- | ---: | ---: | --- |
| `ScatterUpdate` | 1008 | 36.047 | `index_copy_` K/V 写入 |
| 额外 `aclnnInplaceCopy_Cast` | +2571 | 6.411 | 浮点转换与 int8 cast |
| 额外 `aclnnMul` | +1008 | 4.631 | 乘静态 scale |
| `aclnnAdd` | 1008 | 5.639 | 加 offset |
| `aclnnClamp` | 1008 | 3.731 | 饱和截断 |
| `aclnnRound` | 1008 | 2.118 | 舍入 |
| `aclnnClampMin` | 504 | 1.448 | 下界截断 |
| decode 图内写入小计 | — | **64.379** | 约 0.128 ms/层步 |
| `_c8_nd_quant_scatter` | 136 | 20.397 | prefill 量化写入 |
| **写入合计** | — | **84.776** | 占 I2 设备 **2.515%** |

图参数刷新在 `UpdatableGraph` 的 update stream 上按 8 个捕获任务（对应 8 层）执行，无单独命名的设备 kernel；host self 总增量 219 ms 已计入主机侧开销。

## 3. 停止结论与回滚

即使将全部 INT8 图内写入和 prefill 量化设备时间归零，I2 最多缩短约 **2.52%**，而 1.20× B0 需要 TP1 缩短 27.7%、TP2 缩短 30.6%。FIA 总计更大且单次已快于 B2 BF16 FIA，旧 Triton 图内写入路径存在图回放非法地址风险；按 #44 停止 B 候选，不提交未验证补丁。回滚：无后端代码改动，默认保持 BF16、I2 默认关闭；如需停止所有 I2 路径保持 `native_int8_graph=false` 即可。

## 4. 卡时与原始数据

- 卡时：NPU1 两个 profiler 运行合计约 8.5 卡·分（B2/I2 各约 4 分钟，含服务启动/导出）。
- 原始：[B-profile-summary.json](raw/2026-12-31_pr57-b-int8-profile/B-profile-summary.json)
