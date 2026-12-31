# 多卡 MixKV 与 ACL Graph 部署计划

2026-12-31 · [RSI 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) · [P1 单卡结果](2026-12-30_mixkv-pr41-p1-bf16-graph.md)

**4B TP2 的固定页 INT8 图已有原型，性能未放行。** [#57](2026-12-30_mixkv-pr44-fixed-int8-4b.md) 的 TP2 S3 单轮 B0、B2、I2 为 312.94、276.88、260.63 tok/s。页内容与双卡顺序已有证据，正常路径同步代价和局部缺图风险仍需核实。

## 已有能力和限制

- vLLM-Ascend `27a50dd` 的 [A2/A3 上 Qwen3.5-27B 示例](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L172-L211) 同时设置 TP2 和 `FULL_DECODE_ONLY`。该示例使用 W8A8 和 MTP，不能直接套用到 MixKV。仓库也有 [4B 双卡 ACL Graph 测试](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/tests/e2e/pull_request/two_card/lora/test_qwen35_4b_multi_lora_mtp_aclgraph.py#L124-L168)。
- [TP2 P1](2026-12-30_mixkv-tp2-p1-bf16-graph.md) `35d72ef` 仅在 `graph_decode=true` 时开放单机 TP2。仍需 PP/DP/PCP/DCP 全为 1、BF16 未量化权重、同步调度、无前缀缓存和投机解码。TP2 拒绝 packed。固定页纯 BF16 单 token decode 最多 16 个请求可回放。prefill、混批、INT8 和转换走 eager。
- TP 将一份模型分在多卡上。单卡模型副本做 DP 可以提高总吞吐，不能解决单副本放不下的问题。模型超出单机能力再评估 PP 或跨机 TP。上下文并行还涉及历史分区和归一化，另行设计，不能从 TP 通过推断支持。

## 后续 27B TP4 预算（本轮暂缓）

按官方 [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json) 和 [FP8 配置](https://huggingface.co/Qwen/Qwen3.5-27B-FP8/blob/97f5941bf617e31c5e237364a8602ce3f03a551a/config.json)，64 层中 16 层为全注意力，48 层为线性注意力。全注意力有 24 个 Q 头、4 个 KV 头，头维 256。vLLM `08bdd90` 的 [Qwen3.5 实现](https://github.com/wei0py/vllm/blob/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3/vllm/model_executor/models/qwen3_5.py#L151-L163)采用 [Qwen3NextAttention 的分片规则](https://github.com/wei0py/vllm/blob/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3/vllm/model_executor/models/qwen3_next.py#L311-L325)。当 TP 超过 KV 头数且可整除时，多个 rank 复制同一个 KV 头。

假设 16 个请求各驻留 16,384 token，无前缀共享。每卡有效 K/V 字节 = 总驻留 token × 16 层 × 2（K 和 V）× 本地 KV 头数 × 256 × 每元素字节。下表为单卡有效载荷，不含页对齐、scale、GDN 状态、通信缓冲、图池和临时空间。最后一列按 #42 两套等页数存储估算，实际分配取决于预留页数。

| TP | 每卡 Q/KV 头 | BF16 KV | 仅 INT8 KV | BF16 与 INT8 双份 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 12 / 2 | 8 GiB | 4 GiB | 12 GiB |
| 4 | 6 / 1 | 4 GiB | 2 GiB | 6 GiB |
| 8 | 3 / 1 | 4 GiB | 2 GiB | 6 GiB |

[官方 BF16 权重元数据](https://huggingface.co/api/models/Qwen/Qwen3.5-27B/revision/81a287ca484a5e71148f5beb7f367bb5286d70f9)约 51.75 GiB，理想均分到 TP2 为每卡 25.87 GiB。若完整权重常驻，叠加上述 BF16 KV 已约 33.87 GiB，超出每卡 32 GiB 的示例预算。即使纯 INT8 页降至约 29.87 GiB，也必须实测剩余空间是否足够。TP4 的理想权重加 BF16 KV 约 16.94 GiB，适合作为长请求起点。TP8 能继续分摊部分权重，KV 不再随卡数减半，还要承担额外通信。实际按最紧张的 rank 定容量。D1 共享页池和 TP2/4/8 预算计算器见 [D1 报告](2026-12-30_mixkv-d1-shared-page-pool-27b.md)；其中 D1 稳态 INT8 页为 BF16 载荷的一半，但 prefill 峰值和回退预留仍需计入。

## 实施顺序

[本轮任务 57-C](2026-12-29_mixkv-rsi-int8-graph.md#L233) 使用 2、3 号卡。0、1 分别用于 TP1 调度与 INT8 路径。先做 S3，独立计时，不跨卡组、TP 或提交计算加速比。

1. **冻结起点。** vLLM `08bdd90`，Ascend `261b319`。依次核对实际图描述符、全组判定、真实通信次数和主机等待。保留 BF16 默认。
2. **保留 TP2 A1 恢复语义。** `52cb41c` 已按全局 KV 头切分固定 scale，覆盖缺参首写前全组回退、单 rank 部分写入失败后的整批重算和 HCCL 顺序。保持 `graph_decode=true`，不用重新合并 A1。[#52 D1](2026-12-30_mixkv-d1-live-910B.md) 已证实单卡物理页复用，但等显存容量下降。先修复 attention/GDN 重复常驻，驻留量与尾延迟同时改善前不接入 TP2。
3. **先保正确性。** 增加单 rank 只缺目标图但仍有更大形状、末批及通信异常测试。按实际执行描述符协调。通信无法保证一致时中止和恢复，不能让单 rank 继续执行。
4. **再改性能。** 比较 B2/I2 的稳态解码和同步等待，按实测优化静态能力校验。保留运行时动态检查与注入回退测试。每项复验 TP2 输出、逐页、HCCL 顺序与 S3 速度。
5. **后续阶段，27B 原生通过后再扩展 P1 到 TP4。** 保留默认关闭的能力开关，首版 PP/DP/PCP/DCP 均为 1，无投机、无转换、固定页、BF16 权重。复用原生并行组和集合通信。启动时取全组支持的图形状、资源与页预算交集。复用调度器下发格式、请求顺序和版本，所有 rank 对同一步使用一致的有效行、填充、图类型及通信顺序。禁止某个 rank 自行退图。动态条件不一致时，进入计算前全组协调回退。已发生部分写入或通信失败时中止该步并恢复或重算。稳定路径避免额外逐 token 主机同步。

## 验收与部署选择

- 每个 TP 按[固定页对照表](2026-12-29_mixkv-rsi-int8-graph.md#L272)，保持卡组、模型快照、权重格式、请求到达轨迹和总显存预算一致。权重量化另开对照，在同权重下隔离 KV 收益，最终任务质量仍对全 BF16。TP2 放不下时报告容量边界，在共同可行负载比较，不把 OOM 算成加速。
- 先看 16K c8。c1 仅诊断，c32 看实际解码批次、退图、排队和抢占。记录最慢 rank 的整步时间、通信等待、有效 decode token 回放覆盖率、每卡物理峰值和达标请求数/秒。TP1、TP2 各自报告。
- Agent 按任务难度选择允许的精度，后端根据上下文长度、在途负载和可用容量选择已验证路径，显式 BF16 不降档。先用真实请求分布决定图形状。按任务配对看全部模型请求、工具和重试的平均耗时，目标下降至少 10%，成功率差单侧 95% 下界 ≥−2 个百分点。未达标的场景保持 BF16。
