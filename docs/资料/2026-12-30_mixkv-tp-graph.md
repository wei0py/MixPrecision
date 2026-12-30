# 多卡 MixKV 与 ACL Graph 部署计划

2026-12-30 · [RSI 执行计划](2026-12-29_mixkv-rsi-int8-graph.md) · [P1 单卡结果](2026-12-30_mixkv-pr41-p1-bf16-graph.md)

**4B 的单机 TP2 BF16 图已在两张 910B4 验证。** [#48 的最终配对](2026-12-30_mixkv-tp2-p1-bf16-graph.md) 中 P1 为 665.22 tok/s，原生为 663.27 tok/s。该结果限定于 BF16 和本次配置。多卡原生 INT8 图、27B 和 TP4 仍未实测。

## 已有能力和限制

- vLLM-Ascend `27a50dd` 的 [A2/A3 上 Qwen3.5-27B 示例](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/docs/source/tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md#L172-L211) 同时设置 TP2 和 `FULL_DECODE_ONLY`。该示例使用 W8A8 和 MTP，不能直接套用到 MixKV。仓库也有 [4B 双卡 ACL Graph 测试](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/tests/e2e/pull_request/two_card/lora/test_qwen35_4b_multi_lora_mtp_aclgraph.py#L124-L168)。
- [TP2 P1](2026-12-30_mixkv-tp2-p1-bf16-graph.md) `35d72ef` 仅在 `graph_decode=true` 时开放单机 TP2。仍需 PP/DP/PCP/DCP 全为 1、BF16 未量化权重、同步调度、无前缀缓存和投机解码。TP2 拒绝 packed。固定页纯 BF16 单 token decode 最多 16 个请求可回放。prefill、混批、INT8 和转换走 eager。
- TP 将一份模型分在多卡上。单卡模型副本做 DP 可以提高总吞吐，不能解决单副本放不下的问题。模型超出单机能力再评估 PP 或跨机 TP。上下文并行还涉及历史分区和归一化，另行设计，不能从 TP 通过推断支持。

## 为什么优先评估 TP4

按官方 [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json) 和 [FP8 配置](https://huggingface.co/Qwen/Qwen3.5-27B-FP8/blob/97f5941bf617e31c5e237364a8602ce3f03a551a/config.json)，64 层中 16 层为全注意力，48 层为线性注意力。全注意力有 24 个 Q 头、4 个 KV 头，头维 256。vLLM `08bdd90` 的 [Qwen3.5 实现](https://github.com/wei0py/vllm/blob/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3/vllm/model_executor/models/qwen3_5.py#L151-L163)采用 [Qwen3NextAttention 的分片规则](https://github.com/wei0py/vllm/blob/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3/vllm/model_executor/models/qwen3_next.py#L311-L325)。当 TP 超过 KV 头数且可整除时，多个 rank 复制同一个 KV 头。

假设 16 个请求各驻留 16,384 token，无前缀共享。每卡有效 K/V 字节 = 总驻留 token × 16 层 × 2（K 和 V）× 本地 KV 头数 × 256 × 每元素字节。下表为单卡有效载荷，不含页对齐、scale、GDN 状态、通信缓冲、图池和临时空间。最后一列按 #42 两套等页数存储估算，实际分配取决于预留页数。

| TP | 每卡 Q/KV 头 | BF16 KV | 仅 INT8 KV | BF16 与 INT8 双份 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 12 / 2 | 8 GiB | 4 GiB | 12 GiB |
| 4 | 6 / 1 | 4 GiB | 2 GiB | 6 GiB |
| 8 | 3 / 1 | 4 GiB | 2 GiB | 6 GiB |

[官方 BF16 权重元数据](https://huggingface.co/api/models/Qwen/Qwen3.5-27B/revision/81a287ca484a5e71148f5beb7f367bb5286d70f9)约 51.75 GiB，理想均分到 TP2 为每卡 25.87 GiB。若完整权重常驻，叠加上述 BF16 KV 已约 33.87 GiB，超出每卡 32 GiB 的示例预算。即使纯 INT8 页降至约 29.87 GiB，也必须实测剩余空间是否足够。TP4 的理想权重加 BF16 KV 约 16.94 GiB，适合作为长请求起点。TP8 能继续分摊部分权重，KV 不再随卡数减半，还要承担额外通信。实际按最紧张的 rank 定容量。D1 共享页池和 TP2/4/8 预算计算器见 [D1 报告](2026-12-30_mixkv-d1-shared-page-pool-27b.md)；其中 D1 稳态 INT8 页为 BF16 载荷的一半，但 prefill 峰值和回退预留仍需计入。

## 实施顺序

[下一批任务](2026-12-29_mixkv-rsi-int8-graph.md#L179)中 4B TP2 和 27B 准备可同时开始。以下按模型列出依赖。

1. **冻结 4B TP2 起点，并行准备 27B。** `35d72ef` 只有一组最终配对，后续在同一集成提交复验。目标节点已有四张 910B4 的记录，尚缺 27B 权重快照。按 32 GiB/卡估算，TP4 的 15.06 GiB 余量还要覆盖运行时开销。先用真实 BF16 权重、关闭 MixKV，记录拓扑、每卡可见内存、HCCL、图捕获峰值与可驻留 token。FP8 另验。
2. **27B 原生通过后再扩展 P1 到 TP4。** 保留默认关闭的能力开关，首版 PP/DP/PCP/DCP 均为 1，无投机、无转换、固定页、BF16 权重。复用原生并行组和集合通信。启动时取全组支持的图形状、资源与页预算交集。复用调度器下发格式、请求顺序和版本，所有 rank 对同一步使用一致的有效行、填充、图类型及通信顺序。禁止某个 rank 自行退图。动态条件不一致时，进入计算前全组协调回退。已发生部分写入或通信失败时中止该步并恢复或重算。稳定路径避免额外逐 token 主机同步。
3. **4B TP2 先集成 [A1](2026-12-30_mixkv-pr44-a1-recovery-a2-screen.md)。** `35d72ef` 接入 `02e457e`，保留 `graph_decode=true`，INT8 使用原生 eager。按模型、层和全局 KV 头加载 scale，复制头使用相同参数。逻辑块与格式版本全组一致，地址、页表缓冲和 workspace 各卡持有。先验单 rank 缺参时全组首写前回退，再验迁移中途失败后的整批重算。A2 关闭。D1 从 `1ca8239` 并行接入单卡物理分配，验证真实回收与复用后再接 TP2。HCCL 不传整段历史。
4. **接通 TP 下原生 INT8 图。** 先在相同 TP 的 eager 模式验证页内容，再按格式与本地头形状独立捕获。更新每步长度、slot、页表与 GDN 索引，校验实际执行任务。首版优先覆盖低并发和常见满批，按运行时层数检查全部全注意力层。4B 的 8 层断言不能硬编码到 27B。测试请求替换、跨页、单 rank 缺图或校准缺失、抢占重算和混批切换，要求无挂起、无错页、无陈旧结果。关闭 INT8 图应保留兼容的 INT8 eager 和 BF16 图。
5. **再做性能搜索。** 短上下文、低并发先看权重读取和 HCCL 未被计算覆盖的时间。通信占主导时，先比较能放下模型的较小 TP、卡间拓扑和原生通信融合。内存受限时优先 D1 和按精度组批。若整批退图主导，再给同精度组批设置等待上限，并统计排队与尾延迟。图回放能减少提交开销，KV 量化只直接减少相关注意力层的 KV 流量，均不能消除 TP 通信。

## 验收与部署选择

- 每个 TP 单独做[四组对照](2026-12-29_mixkv-rsi-int8-graph.md#L134-L148)，保持卡组、模型快照、权重格式、请求到达轨迹和总显存预算一致。权重量化另开对照，在同权重下隔离 KV 收益，最终任务质量仍对全 BF16。TP2 放不下时报告容量边界，在共同可行负载比较，不把 OOM 算成加速。
- 先用短请求低并发和约 16k 长请求分别检查延迟与容量。记录最慢 rank 的整步时间、通信等待与重叠、有效 decode token 回放覆盖率、每卡峰值、抢占、达标请求数/秒和每卡吞吐。只在可行时试 TP8。若有 8 卡且 4 卡能装下模型，比较单个 TP8 和两套独立 TP4 副本，记录路由与排队。
- Agent 按任务难度选择允许的精度，后端根据上下文长度、在途负载和可用容量选择已验证路径，显式 BF16 不降档。先用真实请求分布决定图形状。按任务配对看全部模型请求、工具和重试的平均耗时，目标下降至少 10%，成功率差单侧 95% 下界 ≥−2 个百分点。未达标的场景保持 BF16。
