# PR #62 第二轮｜恢复混合解码性能

**开发基线** [Ascend #13 `goal/pr60-joint` @ `df2e83b`](https://github.com/wei0py/vllm-ascend/commit/df2e83b58148260344f4cdd4c8441326e6dbde85) + [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)。[Ascend #14 `8fb803c`](https://github.com/wei0py/vllm-ascend/pull/14) 仅作复现对照，等待设 0。

**当前决策**　保留原生 BF16 默认，停止 M2 增大等待与 M4 原策略调参。优先修复同一步里不同请求精度导致的执行路径退化。A3 按 [#63](https://github.com/wei0py/MixPrecision/pull/63) 独立验证，不把换卡当作修复。以下保留原始分工。M5–M7 已有阶段结果，M8 见 #70。认领以[本轮任务](mixkv-pr69-next.md)和[进度](../进度.md)为准。

- [ ] **M5 · NPU 0，固定布局分组直读**　按请求拆分 attention 行，BF16 和 INT8 各读原生分页 KV，按原顺序写回。消除因邻居精度不同产生的历史迁移与展开。
- [ ] **M6 · NPU 1，混批图回放**　先开发 4+4 形状的图描述符与缓冲区，M5 正确后接入。用同布局 eager 对照，保留安全退图。
- [ ] **M7 · NPU 2、3，双卡与显存**　先实现跨 rank 校验与显存预算，接入 M5/M6 后验证尾批、故障重建及真正的 TP2 混批性能。
- [ ] **M8 · CPU → 0，质量归因和路由**　复核统计脚本，隔离三道 BF16 退化。先证明有可获益的任务区间，再开发选档规则。

## 第一轮结论与边界

| 来源 | 可复核结果 | 决策 |
| --- | --- | --- |
| [#64 M1](https://github.com/wei0py/MixPrecision/blob/16a83d118f2fd371592c78555c8da434069313f3/docs/资料/2026-12-31_mixkv-pr62-m1.md) | 同一步两精度输出与同精度参考一致。65 个混合解码步均退图。首个 INT8 请求有 native → legacy 迁移 | 保留 M0 功能参考，精度一致不代表布局稳定 |
| [#66 M2](https://github.com/wei0py/MixPrecision/blob/b076c000f422a76f15acd3dc9f5636f2451da4e2/docs/资料/2026-12-31_mixkv-pr62-m2.md) | TP1 S3 吞吐 B0 / M0 / M2 为 248.41 / 12.55 / 12.65 tok/s。TPOT P95 为 30.56 / 625.59 / 624.14 ms。各完成 32/32，联合达标 25 / 0 / 0 | 30.6 ms 等待预算下 S3 重排 0 次，M2/M0 1.0076×。停止调等待窗口 |
| [#67 M3](https://github.com/wei0py/MixPrecision/blob/b93c9341b1764bf5694270e26d58f072ffeb9925/docs/资料/2026-12-31_mixkv-pr62-m3.md) | TP2 安全探针通过。S3 的 333.52 / 284.74 tok/s 是 B2A / I2A 两个纯精度臂，I2A/B2A 0.854× | 缺 TP2 混批计时。首次恢复因临时申请 502 MiB OOM，限制 KV 至 1.9 GB 后通过，默认预算待验 |

[#65 M4](https://github.com/wei0py/MixPrecision/blob/5083878f07b738149f87cac788d3ab88fda88904/docs/资料/2026-12-31_mixkv-pr62-m4.md) 在并发 8、关闭 trace 时两端各完成 160/160，B0 成功 127，路由成功 124，平均 4.981 → 5.888 s（慢 18.21%）。3 lost、0 gained，均为显式 BF16 的 failure_retry。INT8 子集两端均成功 40/40，但平均 0.842 → 2.618 s。

[原报告](https://github.com/wei0py/MixPrecision/blob/5083878f07b738149f87cac788d3ab88fda88904/docs/资料/raw/2026-12-31_pr62-m4/M4-compare-holdout.json) 记下界 −3.730 pp。按[仓库 regression_bound](https://github.com/wei0py/MixPrecision/blob/5083878f07b738149f87cac788d3ab88fda88904/dataset/mixkv-eval/compare_kv.py) 对 160 个独立任务、3 次退化反演二项分布，单侧 95% 下界为 **−4.774 pp**。两个结果均低于 −2 pp。点估计 −1.875 pp 不能代替下界。

- [调度记录](https://github.com/wei0py/MixPrecision/blob/b076c000f422a76f15acd3dc9f5636f2451da4e2/docs/资料/raw/2026-12-31_pr62-m2/M2-sched-trace-summary.json) 有 4174 个混合接纳步，运行前 4+4 共 4039 步，优先覆盖该形状。[部分 trace](https://github.com/wei0py/MixPrecision/blob/b076c000f422a76f15acd3dc9f5636f2451da4e2/docs/资料/raw/2026-12-31_pr62-m2/M2-M0-S3-trace-partial.json) 仅用于区分 prefill 与 mixed_formats，完整吞吐取关 trace 的 32 条请求。不要据此把全部损失归给图回放。
- [M1 配置](https://github.com/wei0py/MixPrecision/blob/16a83d118f2fd371592c78555c8da434069313f3/docs/资料/raw/2026-12-31_pr62-m1/run-config.json) 的 split_mixed_layout=false。[布局冻结](https://github.com/wei0py/vllm-ascend/blob/df2e83b58148260344f4cdd4c8441326e6dbde85/vllm_ascend/attention/mixed_kv.py#L2252) 在未拆分时会让混合请求走 legacy。[图选择](https://github.com/wei0py/vllm-ascend/blob/df2e83b58148260344f4cdd4c8441326e6dbde85/vllm_ascend/worker/v2/model_runner.py) 对多精度返回 mixed_formats。两处需分开治理。仅开启已有 split 不能证明 BF16 也分页直读，不能恢复混批图。
- #64–67 为独立回传 PR，未在本轮合并。M8 从 [#65 固定快照](https://github.com/wei0py/MixPrecision/tree/5083878f07b738149f87cac788d3ab88fda88904/dataset) 取 runner、清单与数据，记录 SHA。M5–M7 从联合版开独立分支。所有开关默认关闭，不依赖 #14 排队策略，不修改公共 vLLM 核心。

## M5　优先去掉历史数据搬运

1. 在固定页显式 bf16/int8 路径复用 native_int8_decode、split_mixed_layout 与现有布局注册表。先用同一短回放对照 M0、仅 split、候选；按步采集迁移、历史 gather 字节、临时内存、FIA 和整步时间。只切换 split 作归因，不恢复旧 A2 融合历史 gather 搜索。
2. 在 attention/mixed_kv.py 为每步构建一次行索引及逆映射。保留 INT8 原生 ND 页与校准，BF16 复用分页视图和直接写页，按子集取 slot、长度、页表与 query，分别调用分页 FIA 并恢复原行顺序。共享模型前向和其余层，不做两次整模 forward。每请求全程同精度、覆盖完整历史，无需跨格式 LSE。禁止把 INT8 页静默解释为 BF16。
3. 从 prefill 到纯 decode 再到尾批保持请求布局。保留混合 prefill/decode 的正确路径；不能对已驻留页换读法。缺能力时在分配前拒绝候选，已写入后只能走同布局回退或明确重算。逐请求核对取消、slot 复用、抢占、跨页和重新入队。
4. 入围要求：混合稳态 decode 无因混批产生的全历史迁移、无全历史 gather，逐页/scale 与同精度参考一致，输出与同精度参考一致且无串页。先用 16K 入、64 出、c8 小样，交付 M5 SHA 给 M6/M7。未过正确性不扩大计时。

## M6　保留一次整模图

先在 CPU 构造描述符和排列单测。首版只捕获固定 4+4 两组的纯单 token decode，按有序子组大小、页布局、图尺寸及 TP 区分。相同组数但不同请求排列必须刷新索引、slot、长度和页表。复用持久缓冲及现有参数更新接口，不缓存动态地址。原纯精度图不变。未覆盖的 7+1、1+7、3 条尾批与 prefill 先回到 M5 同布局 eager，统计回退耗时，再据占比决定是否扩形状。

对比 M5 eager、M6 graph，报告实际 4+4 回放分母、命中率、捕获显存和完整 step。先证明目标形状真实回放且输出一致。若额外捕获挤占 KV 导致 OOM 或吞吐未超过父版波动，关闭图候选，保留独立 M5 结论。

## M7　TP2 安全与性能分开

按 rank 校验分组顺序、格式、实际补齐描述符与页表映射。全组同意才回放，单 rank 缺图全组走同布局 eager；通信未知保留 watchdog 和失败重建。覆盖 4+4、非对称混合、8→3、取消、重用和重启首批。页校验必须含真正混合步。检查 HCCL 序列、最慢 rank、峰值 HBM 和迁移临时量。默认预算与 1.9 GB 压力分列，先验余量，不足则报告边界并停止，不以限额通过替代默认通过。

正确后用相同 SHA 测 TP2 B0 和混合候选。B2A/I2A 只作精度归因。先做短样，若仍接近 M0 慢路径，不重跑完整慢基线。A3 使用 HardwareProfile 与实际算子探针，逐 rank 取能力交集，禁止固化 910B 等待值和内存预算。

## M8　先核实风险与收益空间

- 复用 compare_kv.py tasks，补 (160,3)、(160,0) 单测，核对有效 ID、置信方法和重试计入方式。200 轮请求不等于 200 道独立任务。核对原始结果与 #65 摘要，保留两种口径及差异原因。
- 仅将 failure_retry-018、026、027 作为诊断回归，配相同类型未翻转样本。相同 prompt、模板、种子与到达顺序下，逐项比较 B0、原生关前缀、全显式 BF16、同批混精中的 BF16。先串行后 c8，定位首次输出分歧和同批邻居影响。未隔离前不把退化归因于量化或固定页数值。区分模拟失败题与真实工具重试。
- #65 被选中的 40 题只占 B0 全题累计时间约 **4.22%**（40 × 0.841808 / (160 × 4.981278)）。其他题耗时不变时，即使这部分耗时归零也达不到 10%。另外测排队外溢。用开发集按难度、上下文和工具阶段统计耗时权重，找兼顾质量与收益的高耗时子集；没有证据就维持 BF16，禁止只提高 INT8 比例。
- 原留出集不再调参。候选冻结后另用独立集，对照全原生 BF16、全显式 BF16、全 INT8 和路由，逐轮取证与关 trace 计时分开。真实工具不可用则写未验收。

## 交付与停止

1. 统一 4B、910B4、显式固定页、异步、prefix 关、逐请求精度固定。B0 保留部署默认。复用 [kv-eval](../../dataset/mixkv-eval/run_kv_eval.py) 的 mixed 奇偶交替，记录实际批次。短样先看正确性与步耗时，不计作正式 S3。仅入围版做 S3，16384 入、1024 出、c8、32 条、预热 1、seed 910、窗口 17408、max_num_seqs 32、显存利用率 0.75。不要重跑 #66 的完整慢臂。
2. 工程筛选目标为 S3 混合吞吐 ≥同轮 B0 的 0.95×、TTFT/TPOT P95 各退化 ≤5%、无新增失败、无精度饥饿。先用父版小样隔离收益，入围后对 B0 做 ABBA、BAAB，报告联合 SLO、分精度等待与最慢 rank。若未达，按实测瓶颈停止或缩小适用范围，不启动大规模路由评测。该目标只代表控制混用开销。
3. 正式收益另做 ≥6 独立交叉块，吞吐比单侧 95% 下界 >1。最终真实 Agent 全题平均耗时相对原生 BF16 降低 ≥10%，含全部模型调用、工具、失败与重试，成功率差单侧 95% 下界 ≥−2 pp。未通过不切默认。每项独立 PR 回填父子 SHA、开关、原始 JSON、异常、卡时和回滚。

## 附录　第一轮原始任务（已归档，下述任务不再认领）


**第一轮基线** [vllm-ascend `goal/pr60-joint`](https://github.com/wei0py/vllm-ascend/tree/goal/pr60-joint) @ [`df2e83b`](https://github.com/wei0py/vllm-ascend/commit/df2e83b58148260344f4cdd4c8441326e6dbde85)（[Ascend #13](https://github.com/wei0py/vllm-ascend/pull/13)），配套 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)。按提交锁定，#11 与 #12 已包含在联合版中，无需再叠加。

[联合版报告](2026-12-31_mixkv-pr60-final-int8.md) · [原始数据](raw/2026-12-31_pr60-final/) · [进度](../进度.md)

### 决策

从 main `59fcbe6` 开始。#44 的固定页吞吐迭代已结束，1.20× 仍未通过。解除混精研发的前置限制，A3 测量并行开展。目标是让简单且有实测收益的请求使用 INT8，困难或不确定的请求保留 BF16。先证明混用代价可控，再判断任务级选档有没有价值。默认 BF16，全部实验可关闭。

| S3，输出 tok/s | B0 原生 BF16 | B2A 显式 BF16 | I2A 显式 INT8 | I2A/B0 |
| --- | ---: | ---: | ---: | ---: |
| 910B4 TP1 | 248.89 | 250.72 | 251.44 | 1.010× |
| 910B4 TP2 | 318.22 | 324.05 | 285.24 | 0.896× |

TP1 的 INT8 对同路径 BF16 仅快 0.29%。TP2 的 INT8 逐 token 延迟 P95 从原生的 24.16 增至 26.61 ms。固定页仍保留 BF16 与 INT8 两份存储，不推断容量收益。旧 A2 迁移路径曾低于基线，保持关闭。暂缓 INT4、共享池、请求内换精度、8B 和长度扫描。

### 认领与依赖

- [ ] **M1 · NPU 0**　打通异步显式混批，交付请求级精度与执行轨迹核验。
- [ ] **M2 · NPU 1**　开发有等待上限的同精度组批，减少整批退图，防止少数精度请求饥饿。
- [ ] **M3 · NPU 2、3**　验证 TP2 一致性、故障退出和重建，量化双卡额外开销。
- [ ] **M4 · CPU → 0**　实现 Harness 按难度选档与固定回放，验证真实任务耗时和质量。

### M1　先让显式混合可核验

在 Ascend 插件检查 `core/mixed_kv_scheduler.py`、`worker/v2/model_runner.py` 和 `attention/mixed_kv.py`。从 #13 新开分支，先测原版能否让两种格式在同一次 forward 正确执行。若不支持，原样记录拒绝或错误，先修格式传递、布局隔离与同精度 eager 回退。每请求显式 bf16/int8，入队后固定，取消、抢占重算和 slot 复用均不得串页。不启用异步 auto、packed 或 prefix caching。

先做短请求和 8→3 尾批，逐请求记录请求格式、实际读写格式、图描述符、退图原因、历史搬运和输出。至少一条同一步包含两种精度的 trace 才算直接混批覆盖。用相同精度单独运行作页、校准、输出参考，不能要求 BF16 与 INT8 彼此逐 token 相同。通过后发布 M0（直接混批基线）的实际 SHA 和开关，交 M2/M3。

### M2　只优化一次组批决策

先用 M0 trace 区分 prefill 引起的退图、异构 decode 退图和纯精度缺图。若异构退图不占关键路径，停止该候选。否则在插件调度入口加默认关闭的独立开关。优先为当前可回放精度接纳同类等待请求，以最老请求的排队时间限制偏好。首版等待预算取同机 B0 一个实测解码步，有空位且无同类可用时不空等。超限立即按原公平顺序接纳，必要时走已验证 M0。禁止为凑批抢占正在生成的请求，禁止改写精度。保留在途 token、取消与公平性语义。

记录按精度拆分的等待 P95/最大值、实际批次、每步回放率、混批退图比例、重算和联合达标吞吐。若持续混合到达使纯批无法形成，如实报告并停止，避免通过压低并发制造收益。

### M3　双卡先安全后性能

在 M0 和 M2 相同 SHA 上分别回归。检查各 rank 请求顺序、格式、补齐后的实际描述符、页与输出。覆盖单 rank 缺图、单侧超时、重启首批、取消和抢占。全组同意才回放，明确缺图全组同精度 eager，无法确认共识时终止并重建。禁止跳过逐步动态协调。测每步 all_reduce、主机取值等待、HCCL 顺序与最慢 rank，核查 TP2 相对 B2A 和 I2A 的额外损失。不得用 TP1 结果放行 TP2。

### M4　将性能收益转为任务收益

复用 `dataset/harness/run_local_agent_baseline.py` 和 #58 的逐轮追踪。增加默认关闭的路由策略，按任务 ID 冻结清单，基于请求到达前可用的难度、风险、工具依赖与已验证受益区间决策。未知、困难及高风险取 BF16。标签仅作离线参照，实际策略不得读取标准答案或测试结果。通过 `vllm_xargs.kv_cache_precision` 显式传入，每轮核查，首版同一任务保持精度。无获益区间则保留 BF16，合成 50% 只作压力对照。

先用 long-context-16k-dev.jsonl 开发。#61 的 24 题留出集两端 22/24，0 lost，保守下界 −11.735 pp，仅作回归。#58 的 168 题为另一配置，不能跨版本拼样本。另冻结独立任务，按任务 ID 配对，覆盖长检索、工具回填、复杂推理及失败重试。按现有保守口径即使零退化也至少需 149 个独立任务，重复运行不增加样本量。真实工具环境缺失时标记未验收。

### 对照与去留

1. 使用 [kv-eval](../../dataset/mixkv-eval/run_kv_eval.py)。先跑 S3，Qwen3.5-4B，16384 入、1024 出、c8、32 条、warmup 1、seed 910、窗口 17408、max_num_seqs 32、显存比例 0.75。固定到达序列和请求哈希。B0 用 native，B2A 用 bf16，I2A 用 int8。M0 与 M2 均用 mixed（按 ID 奇偶交替）。实际任务路由单列，不能用奇偶替代。
2. 增加一次同占比的突发回放验证少数请求等待，冻结指定 ID 的精度清单并在两端校验一致。只给入围版补 S5 32K c8 或 S4 16K c16。正确性开 trace，性能关 trace/profiler。相同物理资源，报告失败、超时、排队、TTFT/TPOT P95、有效吞吐与显存。
3. M2 与 M0 同卡 ABBA、BAAB 两块均改善且超过重复波动，两个 P95 退化各 ≤5%，无饥饿、无新增失败才保留。入围后至少 6 个独立交叉块，吞吐比单侧 95% 下界 >1。同步报告相对原生 B0、全 INT8 和较优可用固定策略的净收益。
4. 最终按同批全题平均墙钟（全部模型轮、工具、失败与重试）相对原生 BF16 降低 ≥10%，成功率差单侧 95% 下界 ≥−2 pp。未达标不得切换默认策略。没有混精优势就归档，不追加无证据变体。

各项更新进度，附版本、硬件、校准与负载哈希、开关、原始 JSON、卡时、异常与回滚。复用 HardwareProfile 按能力选路，A3 另建同机基线，禁用跨设备复制调优阈值。