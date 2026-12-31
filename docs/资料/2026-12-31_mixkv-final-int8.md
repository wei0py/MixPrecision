# PR #44｜4B 固定页 INT8 最后一轮优化

**本轮联合开发基线** [vllm-ascend `goal/pr57-a-scheduler`](https://github.com/wei0py/vllm-ascend/tree/goal/pr57-a-scheduler) @ [`469cd87`](https://github.com/wei0py/vllm-ascend/commit/469cd87d5cc094ce155311ae8ea1ea7a869a6115)（[Ascend #11](https://github.com/wei0py/vllm-ascend/pull/11)），配套 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)。

- 这是单卡异步固定页性能基线。服务对照始终为同轮原生 BF16（B0）。MixKV 只用显式 bf16/int8、关闭前缀缓存，保留同步回滚。
- [Ascend #12](https://github.com/wei0py/vllm-ascend/pull/12) `goal/pr57-c-tp2-sync` @ [`101013e`](https://github.com/wei0py/vllm-ascend/commit/101013ea490616e8585edbb7d7d541f374db21e5) 是待集成补丁。两支共同父版 [#10 `261b319`](https://github.com/wei0py/vllm-ascend/pull/10) 仅用于同步回退与追溯。不得使用移动的分支头代替上述提交。
- #58、#59、#60 已依次合入 MixPrecision #44 分支（`ad50c19`、`8ceda07`、`dc0113e`）。评测从 #44 最新分支开始。后端 PR 仍独立。认领和交付更新[进度](../进度.md)，附父子 SHA、开关、原始 JSON、运行日志摘要、卡时和回滚方法。

依据 [#44 现行门槛](https://github.com/wei0py/MixPrecision/pull/44)、[补交记录](https://github.com/wei0py/MixPrecision/pull/44#issuecomment-8241740735)、[#58 质量](https://github.com/wei0py/MixPrecision/blob/85531356faa715c70c1e45d65f4c459242140c3f/docs/资料/2026-12-31_mixkv-pr57-q-agent-quality.md)、[#59 性能与 TP2](https://github.com/wei0py/MixPrecision/blob/f4ffcb784aa941751eea4d50eabab897e1347674/docs/资料/2026-12-31_mixkv-pr57-abc-decode.md)、[#60 写入](https://github.com/wei0py/MixPrecision/blob/8a7dd8b9c9c526a57e9a6af2353b97fcaab220eb/docs/资料/2026-12-31_mixkv-pr57-b-int8-profile.md)。本轮待认领，尚无新实测。

## 结论与改动范围

先保留异步固定页，保证可撤回。BF16 默认，INT8 显式开启。暂缓请求级混精、自动降档、页迁移、D1/D2、INT4、8B 和长度扫描。固定页保留 BF16 缓存和单独分配的 INT8 页，不能按位宽折算可用容量。下一轮要回答两个问题。第一，异步图与跨卡协调放在一起能否安全工作。第二，16K 上哪些 INT8 专属改动有机会减少足够多的整轮时间。

### 证据复核

- [S3 原始数据](raw/2026-12-31_pr57-abc/) 按每次实际输出 token 总数除以墙钟秒数。8 组请求哈希相同，均 32/32 完成、每条 16384 入和 1024 出、0 抢占。原始 build 字段均记为父版 261b319。A、C 所用分支以报告为据，无法仅凭 JSON 还原每次实跑的后端提交。下轮记录运行时实际加载目录、HEAD、脏改动摘要、启动配置与校准文件哈希。
- TP1 异步 INT8（I2A）251.74 tok/s，同调度 MixKV BF16（B2A）250.56，原生关前缀（P0）251.00，部署默认（B0）248.68。I2A 对同路径同步 I2 提升 17.58%，B2A 对同步 B2 也提升约 16.9%。I2A 对 B2A 仅 +0.47%，对 P0 仅 +0.29%。单轮不能区分小收益和噪声。I2A 对 B0 的 TTFT/TPOT P95 分别 +1.14% / −1.28%，联合 SLO 都是 25/32。
- 以本轮 B0 举例，目标 298.41 tok/s，I2A 要从 130.17 s 压到 109.81 s，至少节约 **20.36 s（15.64%）**。新候选按同轮 B0 重新计算。此数值与 #60 引用的旧同步差距口径不同。
- #60 与 #59 的 B-profile-summary.json 是同一 Git blob。同步 4096 入 / 64 出、8 并发下写入占汇总设备时间 2.52%，FIA 为 184.88 ms / 760 次对 199.59 ms / 640 次。调用构成不同，不能把单次降低比例当作整模收益。停止独立写入融合，避免恢复有图回放风险的旧路径。
- #58 合成集逐 ID 复算从 152/168 到 153/168，0 退化、1 改善，按现有保守算法单侧下界 −1.767 pp。I2 210 轮实际执行 INT8，1788 次图回放，0 回退。并发 1，最长输入 3896 token，开 trace。它支持原候选在该集的质量结论，不能覆盖异步联合版或 16K 工具链。原 24 题两端均 15/24，保留旧评分，另行记录提示歧义。
- [Ascend #11](https://github.com/wei0py/vllm-ascend/pull/11) 的 I2A 在 TP2 只做了 32-token 输出探针，每 rank 38/38 次回放。收紧到 1.9 GB 后的抢占测试使用 B2A。[Ascend #12](https://github.com/wei0py/vllm-ascend/pull/12) 的 262.63 tok/s 来自同步 I2，后续版本的 0.662/0.657 ms 是协调探针，不能合成联合版性能。异常注入为两 rank 同时在 all_reduce 前抛错，尚无单边通信故障安全恢复的证据。

## 四卡执行顺序

60-A 从 #11 固定提交新建联合分支。60-C 基于 #12 修复 TP2 后将完整增量交 A 集成，避免重复合并共同父版。A 发布联合 SHA，B 以此为性能候选父版，A/C 共用同一组 TP1/TP2 基线。Q 可先在 CPU 准备数据。先修复下述 TP 失败处理和版本取证，做 CPU 回归再上卡。候选可独立关闭，禁用异步需显式设置 --no-async-scheduling。不要打开异步 auto、packed、prefix caching 或未验证的 TP 拓扑。

| 优先级和卡 | 开发交付 | 验证与停止条件 |
|---|---|---|
| 60-C，2+3 | 在 model_runner.py 区分 TP1、全组明确缺图、无法建立共识。配置 TP>1 时取组失败禁止返回 local_ok。全组已知缺图才同精度 eager；通信结果不明时走超时、终止与重建，不允许单 rank 自行继续。保留按步协调。 | 隔离进程加超时，验证单 rank 缺目标图、3→4 补齐、单侧异常和恢复后首批。对齐每 rank 决策、序列、页与输出。通过后首次跑联合版 TP2 异步 S3 B0/B2A/I2A。失败就停性能。 |
| 60-A，0 | 联合版 TP1 核对 I2A 取消、复用、抢占重算和页一致性。将版本与运行参数写入原始 JSON。以同版 B0/B2A/I2A 建立 S3 基线。 | 先做短探针，再做关 trace 计时。对比 #11 单独版本排查集成回退，若差异异常再补 P0 原生关前缀。不要重跑旧七组。 |
| 60-B，1 | 只抓异步 S3 的 B2A/I2A 样本，分开纯 decode、prefill、两者混批，按真实批次统计 FIA、图参数更新、排队及设备空闲。估算关键路径上可消除的非重叠时间，再选择下方一项开发。 | 若上界不足以填补同轮差距，就停止该吞吐候选并记录瓶颈，不做六块重复。Profiler 只用于归因，另关 profiler 计时。 |
| 60-Q，CPU 后接 1 | 沿用 #58 runner，增加冻结的 16K 多轮检索和工具回填样本，答案分布在开头、中段、末尾。用独立开发集定位问题，锁定最终候选后才用留出集。 | 联合版逐轮核对请求、实际精度、重试和退图。质量和速度分开跑，速度关闭 trace，保留全部失败与重试。缺长上下文证据时只报告合成集结论。 |

### 只开发有实测空间的方向

1. 若整步主要受 KV 读取限制，优先优化固定页 decode。沿用 [paged_c8.py](https://github.com/wei0py/vllm-ascend/blob/469cd87d5cc094ce155311ae8ea1ea7a869a6115/vllm_ascend/attention/paged_c8.py) 和现有 FIA，检查实际布局、分块、临时复制和 workspace。仅在算子支持时增加可切换的布局或执行配置，保持同一校准与数值契约。已有路径已直接读 INT8 页，避免重复开发直接读取。若换算子需要量化 Q 或重排页面，另立候选验证质量和容量。
2. 若显著时间花在图参数更新，修改 [NativeC8GraphParamProvider.resolve](https://github.com/wei0py/vllm-ascend/blob/469cd87d5cc094ce155311ae8ea1ea7a869a6115/vllm_ascend/attention/mixed_kv.py#L1654)。仅在同一步、同元数据组、同目标描述符内复用补齐后的长度和页表视图，保留逐层绑定与实际更新。请求重排、取消、抢占和步切换立即失效。不得跨步复用动态长度或跳过跨卡一致性判断。
3. 若主要时间来自与精度无关的模型计算，停止在 4B S3 上继续挤单算子。可单独提议将等显存达标吞吐或实际 Agent 平均耗时作为新的研究目标。该变更需单独决策，不计作现行验收通过。

## 本轮结束条件

只允许一个性能候选。按相同输出量计算需要节省的墙钟时间 T(I2A) − T(B0)/1.20。可消除时间上界不足、正确性失败、筛选未超过波动或正式验收不通过，均结束本轮并记录原因，不追加变体。TP2 安全修复和质量工具可独立交付。未通过时保留 BF16 默认与 INT8 关闭，停止 4B 固定页吞吐迭代，另行评审等显存达标吞吐和 Agent 端到端收益。通过全部门槛后再启动请求级混精。

## 基准和放行

- S3 固定 16384 入、1024 出、c8、32 条计时、预热 1、seed 910、window 17408、max_num_seqs 32、显存比例 0.75。每个性能改动与父版同卡轮换 ABBA、BAAB。两块同向且超过父版波动、结果正确才保留。B0 衡量部署净收益，B2A 隔离精度收益。
- 只给入围版做正式验收。S3 对同轮 B0 ≥1.20×，至少六个独立交叉块，单侧 95% 下界 >1，TTFT/TPOT P95 各退化 ≤5%。S5（32K c8）或 S4（16K c16）至少一个复验领先。优先 S5，旧同步版 I2/B2 在这里为 1.023×，不能视为新版本结论。S1 c32 只看容量和退图，S2 c1 只看延迟。最终 SHA 在 TP2 再验安全与 S3，性能单列。独立配对任务成功率差单侧 95% 下界 ≥−2 pp。
- 通过后首个混精候选由 Harness 显式指定请求精度，每请求全程固定。先做限时同精度组批，对比相同到达序列的原生 BF16、全 INT8 和直接混批，报告等待、公平性、回放率、重算和尾延迟。优先让低风险且实测受益的任务使用 INT8。最终按真实 Agent 全题平均耗时下降 ≥10%、成功率差单侧 95% 下界 ≥−2 pp 验收。

## 910B → 910C 及后续设备

- [硬件识别](https://github.com/wei0py/vllm-ascend/blob/469cd87d5cc094ce155311ae8ea1ea7a869a6115/vllm_ascend/device/hardware.py) 已有 A2/A3。沿用 [HardwareProfile](https://github.com/wei0py/vllm-ascend/blob/469cd87d5cc094ce155311ae8ea1ea7a869a6115/vllm_ascend/device/hardware_profile.py) 和 get_current_hardware_profile().supports()。增加对应 MixedKV 能力检查，区分 ND 页、FIA 反量化、图捕获和参数更新。QFA_INT8_PAGED_ATTENTION 代表另一套算子，不能替代当前 FIA 探测。保留已验证路径的 128-token 页等硬约束，不将其扩散为全平台默认值。
- 启动时按 rank 验证算子、形状、页表、校准、图回放和输出，取静态能力交集。动态布局与图状态仍逐步全组决策。图不可用且同精度 eager 已验证才回退。显式 INT8 无可用路径时报错并记录原因。默认部署保留原生 BF16，未知设备不自动启用。
- 参数、调优缓存和基准按 SoC/显存、CANN、torch_npu、框架 SHA、模型、TP 拓扑、布局和形状隔离。910C 到位后先重建本机 B0/B2A/I2A 与 TP2 正确性结果，再决定批次和算子。更高的绝对吞吐不保证 INT8 相对 BF16 的收益更高。
