# 飞廉混合精度优化路线与验收矩阵

> **归档期文档。** 现行栈是 mixkv v0.35（vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1），现行任务见 [进度](进度.md)。本页描述飞廉 0.26 的分步验收；E6 混批的实机 smoke 已在 mixkv 完成，不要把下面的飞廉接口当作现行入口。飞廉进度快照见 [归档](归档-飞廉0.26进度.md)。

目标是在相同模型来源、任务流和 NPU 预算下，由 Harness 为简单任务选择经过验收的低精度 profile，为复杂任务保留 BF16。以全 BF16 为基线，在任务成功率的容许降幅内降低**所有提交任务的平均端到端耗时**，计入排队、Harness、所有模型调用、工具执行及回退重试。

## 先做哪三件事

1. **补齐单实例量化 KV 的实机覆盖。** `72b271d` 已在 910B4、Qwen3.5-4B、TP=1 上通过 INT8、FP8 E4M3、INT4 和 BF16 回归的短请求与 131-token 探针。接着测试固定长上下文，再在 910C 独立复验。保留实际 K/V dtype、scale、GDN 和算子 trace。
2. **用真实 Agent 请求形状找优先项。** 对约 23K 输入、短输出的代表性调用，分别测排队、prefill、decode 和工具耗时。若长上下文 decode 被历史 KV 的 gather 和反量化拖慢，先做直接读 INT8 paged KV。若重复前缀与 prefill 占主导，优先验证前缀复用和 prefill。若线性层或 MoE 占主导，独立验证 W8A16/W8A8。
3. **并行验证策略收益与引擎能力。** 低精度档通过后，用两种精度端点做固定 NPU 预算的难度路由对照。再做单实例共享权重、同一 decode step 按 KV 精度分组执行。用 trace 证明混批，用同预算、同流量比较两种部署方式。

探索 BF16 基线为 Qwen3.5-4B、TP=1，成功 9/24。生产 BF16 基线为 Qwen3.5-35B-A3B、TP=4，成功 21/24，平均耗时 37.897 秒，实际 KV dtype 和镜像标识待补。飞廉首版 `f78badc` 的 INT8 功能验收通过，第二版 `72b271d` 增加 FP8 和 INT4，并保留同提交的 INT8 与 BF16 回归证据。2026-12-26 起，**同一 decode step 混批**改在 mixkv v0.35 新环境验证（CANN 9.3、torch 2.13、`vllm 0.35.0`），Qwen3.5-4B 的 Offline / Server smoke 已通过；飞廉 0.26 栈的 E6 仍待实现。两组基线不要直接对比。[项目进度](进度.md) · [mixkv 实测](资料/2026-12-26_mixkv-v0.35_910B实测.md) · [精度探测和 Agent 对照](benchmark-precision-matrix.md) · [Feilian PR #1](https://github.com/wei0py/feilian/pull/1)

## 飞廉和 Harness 的接口

| 组件 | 实施边界 |
| --- | --- |
| Harness / JiuwenSwarm | 维护任务难度、策略版本和可用 profile。任务开始选档，工具续轮默认沿用。把任务难度、输入长度和历史轮数分别记录。先用规则与 BF16 保守默认值，再用独立数据校准。超出低精度档的长度、工具风险或置信度范围时用 BF16。 |
| 飞廉 API / admission | KV 第一版复用 `agent_hint.requested_kv_precision` 的已有 wire 入口。增加白名单和值域校验，把请求值解析成已启用的 profile，在分配缓存前确定实际精度。请求无提示时用服务默认值，未知值明确拒绝，已知但不支持的档位按预先配置选择明确拒绝或显式 BF16 回退。W/A 第一版由 Harness 选指向同源 checkpoint 的端点。 |
| scheduler / KV manager | 每个已接纳请求绑定有效 profile 和缓存域。首版用各精度独立的可预算块池，复用现有分配、释放、抢占和重算入口。块表、slot mapping、长度、query 分组和输出行顺序必须一致。账本以实际字节计入 K/V、scale、GDN、对齐和临时缓冲。 |
| Ascend 后端 | 复用插件的 attention 选择、KV spec、V1 runner 和量化 backend。每种 profile 记录权重格式、实际激活/累加路径、KV dtype、scale 粒度和布局版本、模型与算子能力。W/A 的跳过层也要可见。逐项开关，从已通过的卡型、模型和配置逐格放行。 |
| MixPrecision | 关联任务、轮次、请求和引擎 step。记录请求及实际 profile、回退原因、实际读写算子、阶段耗时、资源及任务评分。将 profile/算子暴露在结构化日志或测试 trace，指标聚合使用有界标签。 |

当前飞廉 HTTP/引擎层可透传字典形式的 `agent_hint`，Ascend 的强类型解析还没有 `requested_kv_precision`。现有会话缓存管理插件要求开启 prefix caching，INT8 候选又要求它与该插件关闭。首版请求级精度选择可复用字段透传，在缓存分配前独立解析。会话缓存管理在 prefix 与精度隔离通过后接入。跨端点升级发生在新请求或可重放的轮次边界，用原始 token/消息在 BF16 路径重建 attention KV 和需要的 GDN 状态。反量化旧 INT8 KV 无法恢复量化前的值。已执行工具的结果随上下文带入，避免再次执行有副作用的调用。 [JiuwenSwarm 接线](https://github.com/wei0py/MixPrecision/blob/b37e45d661e991994cc2a03bbff1e4fedb82cf45/README.md#在-feilian-镜像中预装精度占位版本) · [飞廉 Hint 解析](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/core/agent_hint/params.py#L32-L60) · [会话缓存插件](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/core/agent_hint/backend.py#L20-L42)

## 第一阶段的固定精度正确性与性能

`72b271d` 的 INT8 和 INT4 分别按 token、head 对 K/V 做对称量化，FP32 scale 随物理 slot 存放。FP8 E4M3 使用每层 K/V 的 per-tensor scale。三档均按 block table 读取历史缓存，再将 K/V 反量化到模型 dtype 后调用 FIA TND。KV head 维度为 `d` 时，普通 attention 每 token/head 的 K/V 用量分别为 BF16 `4d` 字节、INT8 `2d+8` 字节、FP8 `2d` 字节和 INT4 `d+8` 字节，整数档含各自的两份 FP32 scale。实际可容纳的 token 数还取决于 GDN、页对齐、池预留和工作区。候选约束包含 A2/A3、单卡、V1、eager、本地 KV、标准全因果 attention、未量化权重。prefix、speculative MTP、KV transfer/offload 及当前会话 Hint 关闭。[配置约束与混合页预算](https://github.com/wei0py/feilian/blob/72b271d1dc8f51a22aa35f287b26682c52300067/vllm-ascend/vllm_ascend/attention/quantized_kv_config.py) · [KV 读写实现](https://github.com/wei0py/feilian/blob/72b271d1dc8f51a22aa35f287b26682c52300067/vllm-ascend/vllm_ascend/attention/quantized_kv_cache.py) · [FIA 调用](https://github.com/wei0py/feilian/blob/72b271d1dc8f51a22aa35f287b26682c52300067/vllm-ascend/vllm_ascend/attention/quantized_kv_backend.py)

| 实验 | 首次改动或对照 | 测什么 | 通过条件及回退 |
| --- | --- | --- | --- |
| E0 环境和 BF16 基线 | 每种卡用同一候选镜像跑 P0 和 P1 的 BF16 格。候选关闭优化，与已知 BF16 镜像对照。 | 登记飞廉源码、实际 import、镜像 digest、NPU/驱动、CANN/TorchNPU、模型、TP、启动参数。核对 `auto` 实际 dtype、短请求、跨块和约 24K 请求。按 request ID 归类先前请求异常，区分容量拒绝与引擎异常。 | 能重复生成，实际 KV 为 BF16，已知可用场景无新增回归，保留已验收镜像和启动参数。 |
| E1 INT8 首写和读回 | 在 E0 同一镜像、同一卡用 `int8_per_token_head`，沿用 P1 及飞廉探针。 | 单测与 FP32 实现对照量化、scale 下限、零值、离群值、padding slot、乱序物理块、跨块读回、块复用和 GDN 哨兵区域。实机测短输入、`B−1/B/B+1`、约 24K、`prompt+output` 临界值、连续 decode、两条不等长 INT8 请求、取消后复用。B 是引擎实际 block size。 | 两种卡独立给结论。真实 trace 含 INT8 K/V 首写、FP32 scale 和后续 DecodeOnly 读取。检查输出均为有限值、无越界、无 161002，GDN 独立校验通过。BF16 无新增回归。回退到 `auto`，重启后用新缓存。 |
| E2 画像和瓶颈定位 | 同配置比 BF16 与 eager KV8。增加固定 prompt 和输出 token 数的微基准，再做真实 Agent 回放。 | 拆 quantize/scatter、slot 构建、gather/dequant、FIA、GDN、GEMM/MoE、CPU 调度、队列、工具和重试。采 HBM 峰值、预留与活跃的 KV/scale/GDN 字节、workspace、kernel launch 次数。按实际上下文、batch 和阶段切片。 | 能解释差异落在哪个阶段。为 E3/E4/E8 选择优先项。慢于 BF16 的 eager 路径可保留为 正确性参照，或另测容量收益，收益按场景分别报告。 |
| E3 直接读 INT8 paged KV、合并写入 | 优先在 910B/910C 实测已有 paged/FIA 能否消费当前动态 scale。若不匹配，按代价先向量化 slot/gather 或做有界工作区，再评估 Ascend 融合读取。读优化与量化写入融合分开比较。 | 测 1/4/16 并发、1K/8K/24K/近上限上下文、GQA head 映射、不同 block 排列和尾块、segment mask、短长混批。用同一份 INT8 payload/scale 对照 eager 参考，核对输出误差和 logits。用 profiler 验证是否消除了整段 BF16 临时张量。写融合单独查量化值、scale、slot 写入与消耗端同步。 | 固定负载下目标分桶 TPOT 或 workspace 有可重复改善，短请求没有越过预定回归预算，Agent 质量另比 BF16。算子按芯片和 shape 启用，异常配置可切回 eager 参考或 BF16。 |
| E4 prefill 与分块调度 | 分离无历史 prefill 和有历史 prefill。测试首段直接消费新 BF16 K/V 并写 INT8、后续 chunk 读取历史缓存。单独调 `max_num_batched_tokens`、`max_num_seqs` 和分块。 | 比整段及不同 chunk 边界，含同一 batch 内 prefill+decode、跨块、已有前缀和接近上下文上限。检查 logits/质量差、TTFT、decode P95、排队与峰值 HBM。全 BF16 也执行同样调优。 | TTFT 或尾延迟达到目标，同时满足其余 SLO。各开关独立回退。不同 prefill 路径的数值差用预先定义的容差和任务测试验收。 |

准确性分两组。对**同一份量化 cache**，新 kernel 与 `gather + dequant + FIA` 分支比 attention 输出、逐步 logits 和固定 token 前缀的 logprob，容差在实机前按张量 dtype 和参考误差设定。对**全 BF16 与低精度 profile**，用同一 teacher-forced token 序列对比 logits/top-k 及首个差异，再用自由生成测试 EOS、工具参数与任务成功。单轮 token 一致是诊断项。C8 使用 checkpoint 提供的 scale/offset，须核对其精度、粒度、布局和 NPU 支持，再作为可独立比较的 profile。 [Ascend C8 实现](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/quantization/methods/kv_c8.py#L108-L145) · [现有读写单测](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/tests/ut/attention/test_int8_kv_cache.py) · [飞廉短请求探针](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/tools/kv_cache/probe_int8_kv.py)

## 第二阶段的请求级精度和缓存生命周期

| 实验 | 首次改动或对照 | 测什么 | 通过条件及回退 |
| --- | --- | --- | --- |
| E5 双端点 Harness | BF16 与已通过的低精度档分别部署。先显式固定请求档，再启用按难度选择。运行下文的 [路由对照](#端到端对照与负载矩阵)。 | 缺省、非法/不可用 profile、实际精度回传、工具续轮、服务过载或掉线、在轮次边界升级、重试预算及任务隔离。在低精度组易错样本上检查升级是否能找回成功、其额外耗时以及工具是否重复执行。 | 请求和实际精度可关联。健康 BF16 端点能接流，升级成本计入任务耗时。达到质量和延迟门槛后再扩大比例。关闭策略即可走全 BF16。 |
| E6 单实例混合 KV | 共享 BF16 模型权重。按请求 profile 分两种 KV block pool，先在同一 scheduler step 内给 attention 按 KV 布局分组并还原输出顺序，复用现有批处理和 cache 管理。mixkv v0.35 新环境已完成双请求 smoke（同一 decode forward 内 bf16+int8）；飞廉 0.26 栈尚未实现。后续对照与容量实验以 mixkv 新环境为准。[实测记录](资料/2026-12-26_mixkv-v0.35_910B实测.md) | 同一实例同步提交两条长短不同请求，一条 BF16、一条 INT8。再测 0/10/50/90/100% INT8、交错到达、两池各自满、队列公平性、碎片、OOM 受控处理、abort、抢占/重算、块回收。每个 profile 和自身单档对照，强制同一输入和生成配置。 | trace 在同一引擎、同一 decode step 内列出两请求的实际 dtype、block table、算子和输出索引。两池分配、回收和日志一致，验证纯 BF16/纯 INT8 两端退化情况。测分组、padding 与额外 launch 吃掉的收益。停收低精度、排空或重放，再回退到 BF16。mixkv smoke 已满足「同一 forward 两种 dtype」这一条；其余并发、容量和性能格仍待测。 |
| E7 prefix cache 与会话状态 | 先验收同 profile prefix hit，再接会话 Hint。缓存标识绑定同一模型/权重版本、token 链与位置、租户或 cache salt（如部署启用）、KV dtype、scale 契约、layout 版本，以及对应的 GDN 状态契约。保持已有分块与引用计数语义。 | 冷/热、0/50/90% 可复用前缀、23K 系统前缀、重复工具轮、部分块、分叉/共享后缀改写、COW、并发释放、跨 profile 必须 miss。同 profile 命中后比全量 prefill，检验 GDN 恢复后续步。会话管理加入 TTL、close、evict 和取消竞态。 | 匹配的历史块和状态同时有效。dtype、版本或会话边界不兼容时重算。合计 prefix 命中 tokens、TTFT、重算、真实 HBM 和尾延迟后仍有收益。关闭候选域复用可回退。 |

建议 trace 的关联字段为 `task_id, session_id, round, request_id, engine_id, step_id, requested_profile, effective_profile, fallback_reason`。调试时补 rank、attention 状态、算子、cache pool、KV/scale dtype、slot/block 范围、分组大小和命中 token 数。跨精度的回退计数以有效执行路径为准。遇到暂时没有空闲块时，按明确策略排队、拒绝或在重新接纳前回退，避免已经绑定 KV 的请求在 decode 中悄然换档。 [后端选择](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/platform.py#L815) · [V1 KV view 入口](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/worker/model_runner_v1.py#L4267) · [KV manager](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm/vllm/v1/core/kv_cache_manager.py#L210-L310)

## 第三阶段的权重、激活与生产能力

| 实验 | 首次改动或对照 | 测什么 | 通过条件及回退 |
| --- | --- | --- | --- |
| E8 W8A16 与 W8A8 | 同源模型先用 BF16 KV，分开验证 W8A16、W8A8 动态及静态量化。分别检查 dense 线性层、MoE expert，并登记保持高精度的层。Harness 先以不同端点选择模型 profile。 | checkpoint loader、scale/zero point、校准集与留出集分离、GEMM 累加和实际 kernel。固定 token 形状和负载比 prefill/decode GEMM、冷加载、权重常驻、激活量化开销、MoE 路由分布、expert 不均衡与通信。按任务分桶比质量。 | 算子与 dtype 证据完整，单档有净收益且满足质量预算。优先用已有量化插件。若尝试共享实例的 W/A 分组，另算双份权重、激活重排和图占用，单独验收。 |
| E9 生产 TP 和通信 | 先用已能运行的同模型验证 TP 分片，依次到可用的 TP=2/4，再用 35B-A3B、TP=4 做生产对照。EP 只在生产会使用时加入。 | 各 rank 的 KV head shard/复制、block 映射、GDN 状态、量化 scale、collective 次序与同步。测 rank 间 logits 一致及与同 TP BF16 的差异，测最慢 rank、HBM 峰值、HCCL、拓扑、异常退出、重启和吞吐。 | 各 rank 对执行档位与请求顺序达成一致，无解码卡死及状态污染。先比同 TP、同拓扑。省卡另做同 SLO 的容量对照。 |
| E10 图、runner 与 speculative MTP | 已通过的 profile 逐项打开 ACLGraph、需要的 runner 版本、模型 speculative MTP，再看实际生产组合。各步复用 P6 能力探测。 | 比 eager 与真实图 capture/replay。扫 batch shape、KV group 比例、padding、有效 graph hit 及回退。检验 MTP 草稿接受/拒绝、target 验证、接受/拒绝后 KV 与 GDN 更新及 rollback，统计接受率、额外显存、TPOT 与 E2E。 | 确认实际回放/投机路径已命中，无错序或缓存重复写入。全 BF16 开同一功能作对照。开关逐项可回退。 |
| E11 联合量化和更低位宽 | 只组合同一芯片已单独验收的 W/A 与 KV。先做 BF16、仅 W/A、仅 KV、联合四格。W4、FP8 KV、INT4 KV、选择性层精度或 GDN 降精度按收益与硬件支持另开实验。 | 核对实际读写、scale 格式、校准和尾部异常样本，按量化敏感层、长上下文检索、数值推理和工具调用切片，测误差、性能和内存交互。使用混合层精度时测各层页大小、分配与命中。 | 联合档比最强单变量方案有净收益，并过 BF16 质量门槛。随镜像记录真实支持组合。其他模型、MLA 或不同卡型独立准入。 |
| E12 offload、跨端传输与分布式 prefill/decode | 仅在真实会话里有空闲间隙、重算或跨池迁移成本显著时，复用飞廉现有会话/connector 入口，先做同格式的 prefetch/offload，再评估 P/D 拆分。 | 验证 payload、scale、layout 版本、block 生命周期、GDN 恢复、完成栅栏和失败重算。比较 host/网络字节、设备抢占、回迁延迟与重新 prefill 的成本，覆盖慢链路、超时、取消、旧版本数据和峰值并发。 | 同 NPU 和部署预算下任务收益足以覆盖转移、会话粘滞和排队。不兼容的缓存域拒绝读回并按配置重算。保留本地 KV 路径。 |

W8A16 主要检验权重带宽，W8A8 还要检验量化和矩阵乘能否抵消额外开销。当前动态 KV8 明确拒绝量化模型。W/A 变化会影响该请求产生的 KV/GDN，缓存域应随权重 profile 隔离。量化格式、激活精度和 accumulator 以目标芯片所走 kernel 为准。 [Ascend 量化设计](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/docs/source/developer_guide/Design_Documents/quantization.md) · [W8A16 路径](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/quantization/methods/w8a16.py#L30) · [W8A8 dense / MoE 路径](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/quantization/methods/w8a8_dynamic.py#L48)

## 端到端对照与负载矩阵

每种部署拓扑复用 [H0–H3](benchmark-precision-matrix.md#3-harness-路由矩阵) 的口径。H0 全 BF16，H1 全候选低精度，H2 难度路由，H3 使用 H2 相同的低精度比例做随机对照，可按长度桶和到达时段分层。分别测 H2 固定档及 H2+升级，最后用已合格的 profile 扫低精度覆盖率和回退成本，绘制成功率差与平均 E2E 的关系。记录 BF16 成功而低精度失败、BF16 失败而低精度成功的题数，按任务类型与上下文长度决定保留哪些路由条件。在开发集定策略阈值，评估留出集时冻结参数。每种精度的双池与单实例结果分别比较，不同卡数的结果以同 SLO 能承载的有效吞吐单独报告。容量有限时，双池策略实验以两个 BF16 端点为等预算 H0，另用同一总卡数下最佳已验收 BF16 拓扑做最终参照。单 NPU 主线先比较同一卡顺序切换，跨实例分流接入另用足够的卡。性能组之间不共享同一 NPU。

| 负载层 | 必跑切片 | 观察与比较 |
| --- | --- | --- |
| 单请求和微基准 | `B−1/B/B+1`、1K、8K、24K、合法近上限。固定 8/64/256 输出 token，按模型上限留够输出空间。 | 分开定位 TTFT、TPOT 和引擎 decode step。报告固定 token 任务的原始 latency、kernel 耗时、KV 实际字节和峰值 HBM。 |
| 并发和容量 | 1/4/16 并发及实机饱和点。用同一开放式到达流测低、中、近饱和、过载和突发。混合长短输入和输出，区分冷/热 prefix。 | 固定到达率比较排队、P95/P99、超时和拒绝，再按相同 SLO 找最大可承载负载。报告可用 KV token、抢占/重算、两个池的占用与等待、每 NPU 小时成功任务数。保持固定 batch 限额的归因对照，同时做等显存预算的调优对照。 |
| Agent 配对质量 | 先用 24 题做回归。留出集覆盖简单/中等/困难、告警分类、长上下文检索、多步计算、工具调用，并交叉覆盖长度、前缀命中、工具轮数和关键失败集。 | 对同一任务 ID、重复轮次、随机种子和工具 fixture 配对。比分数、答案证据、工具选择/参数/最终状态、失败转移和实际精度。对关键类型单列质量判定。 |
| Agent 时延和稳定性 | 串行归因后，加固定到达回放、工具可控延迟、突发恢复、取消、重试、服务重启和持续高负载。发布前覆盖真实请求混合。 | 比全体任务平均耗时、P50/P95、成功任务吞吐、超时、回退和错误率。同时报告双方都成功任务的配对延迟，检查失败变快是否改变均值。故障恢复后检查块池是否回到稳态、两个精度组是否有饥饿。 |

微基准和回放固定模型快照、镜像、芯片/拓扑、同预算显存、模板、tokenizer、采样、工具 fixture、评分器、超时和到达序列。预热次数、每档独立重复次数和顺序提前写入配置。首轮可交错执行 BF16 → 候选 → 候选 → BF16 检查设备和时序噪声，冷/热缓存分开汇报。记录实际输出 tokens、调用和工具次数。固定 token 微基准用于定位引擎收益，真实 Agent 保留 EOS、工具和回退行为。并发场景记录从任务提交到终态的时间。阶段重叠时用关键路径解释端到端耗时。

## 通过标准和发布

- **正确性门槛。** CLI 可识别、模型就绪、连续生成、实际 dtype 读写、缓存不变量和目标性能分别记证据。能力脚本对当前 eager INT8 有日志解析，新的融合算子和混批需要新的 trace 判定。E1–E12 每格按 `未跑 / 不支持 / 失败 / 通过` 记录，兼容性通过与性能达标分别标注。 [现有能力探测判定](../algorithm/capability.py)
- **质量门槛。** 冻结相对 BF16 的允许降幅 `δ`（绝对百分点）、关键任务和工具风险边界、超时口径及样本规模。以候选减 BF16 的配对成功率差计算单侧 95% 置信下界，要求下界高于 `−δ`。样本量依据 pilot 的配对不一致率和预定检验效能确定。重复题按任务聚类。关键切片样本数不足时继续收集。24 题一次每题约 4.17 个百分点，适合检查接线、评分和明显回归。
- **收益门槛。** 候选路线要降低全体任务平均耗时，超时、拒绝和重试进入分母。预先约定最小收益、P95、超时和 OOM 的实际 SLO。报告配对耗时差及置信区间，并用成功任务吞吐和双方都成功的配对耗时检验快速失败影响。候选在单请求或某长度桶无收益时可以缩小适用范围，再按真实混合负载重新验收。
- **发布和回退。** 依次做离线、影子决策、小流量、逐级放量。影子只记录建议档位，工具调用仍由正式请求执行。比较 BF16 基线的成功率、端到端时延、路由分布、每个 pool 的压力、回退与错误率。线上没有即时标签时接入工具状态、错误和采样复评。触发守门条件时 Harness 先切回全 BF16，停收低精度请求，按原 profile 排空已有请求或用 BF16 重放，必要时回滚镜像。演练回退前后真实精度、请求成功、会话恢复和池占用。

建议每个实验格保存 `manifest.json`、能力探测报告和服务日志、运行时 trace、性能汇总及 Agent `tasks.jsonl`。清单至少包含实验编号与对照格、飞廉/MixPrecision/Harness 提交、镜像 digest、硬件和依赖、模型与量化来源、实际执行 profile、负载与数据版本、随机种子、开关、通过条件和回退方式。任务结果补迟到、超时、队列、所有模型与工具调用和精度变更。现有串行 runner 已有逐题耗时和逐请求观测。开放式到达、引擎内阶段计时、混批 trace 与统计门槛随实验接入。 [串行评分与报告实现](../algorithm/agent_baseline.py) · [模型请求观测实现](../algorithm/model_trace.py)

## 首轮可执行作业

1. 用现有 [P0/P1 作业参数](benchmark-precision-matrix.md#探索环境和-mtp-运行方式) 在 910B 上复跑 `72b271d` 的 `auto,int8_per_token_head,fp8_e4m3,int4_per_token_head`。检查实际 import，保留短请求、跨块和 1K、24576-token 探针结果及引擎读写证据，再在 910C 按相同流程复验。
2. 通过 E1 后，用现有 `mode=agent_baseline`、`baseline_precisions=bf16,int8` 跑探索环境 24 题。用 E2 做实际 Agent 请求长度的画像，登记每档成功数、失败类型、平均 E2E 和 HBM。由瓶颈决定优先做 E3、E4、E7 的前缀部分或 E8。
3. 有通过质量和时延初筛的低精度档后，执行 E5 的固定预算路由对照，采低精度覆盖率与回退成本。按 E6 验证同一步两种 KV 精度，再按生产实际需求挑选 E7/E9/E10。每轮结果更新到 [项目进度](进度.md)。
