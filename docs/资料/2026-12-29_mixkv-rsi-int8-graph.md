# MixKV 实验计划｜4B 固定页 INT8 验收与图回放开发

更新于 2026-12-30 · [项目进度](../进度.md) · [性能对照](../性能对照.md) · [#35 的 910B 记录](2026-12-29_mixkv-rsi-pr32-910B.md)

**当前排期以[4B 四卡执行单](2026-12-29_mixkv-rsi-int8-graph.md#L179)为准。** 本轮只测五个典型组合，并行开发固定页 INT8 图。下方保留以往技术分析，其他模型与共享页池暂缓。

## #43 确立了 BF16 图回放基线

[910B4 报告](2026-12-30_mixkv-pr41-p1-bf16-graph.md) · [P1 后端 PR #6](https://github.com/wei0py/vllm-ascend/pull/6) · [A 后端 PR #5](https://github.com/wei0py/vllm-ascend/pull/5)

同卡、同模型、`mixed-3way` c16，按原生→P1→P1→原生运行。每轮 63/63 请求成功，计时关闭 trace。**两端均为 BF16 图回放。**

| 两轮均值 | P1 开启 MixKV | 原生 BF16 关闭 MixKV |
| --- | ---: | ---: |
| 输出 tok/s | 536.55 | 537.52 |
| TPOT P95 ms | 27.90 | 27.74 |
| TTFT P95 ms | 509 | 533 |

P1 达到原生图吞吐的 99.8%，独立 profile 的 Computing 为 73.86%。报告中 0.9655 是两组成对 TPOT 比（原生/P1）的单侧 95% 下界，仅适用于该指标。独立 trace 中 138/138 条纯 BF16 c16 decode 记录命中图，混合格式回退 eager。逐 token 对照覆盖换请求和跨页。首版阶段目标已满足，多机稳定性、真实混批性能和 Agent 收益仍待验证。

#42 的纯 INT8 只在 eager 下与 BF16 配对。不能把两份报告的吞吐相除来估算图加速或 INT8 损失。**任务 5 以同轮 P1 为精度对照，同时保留关闭 MixKV 的原生 BF16 图作为最终服务对照。**

## #42 证明了纯 INT8 eager 直读可行

[实现记录](2026-12-29_mixkv-pr41-a-native-int8-nd.md) · [910B4 测试报告与命令](2026-12-30_mixkv-pr41-a-910B-test-report.md) · [后端提交](https://github.com/wei0py/vllm-ascend/commit/062ec4a09e3d6b2bbf901af335e5060da255dc97)

同卡 eager、固定页，关闭异步调度和前缀缓存。`mixed-3way` 的 63 条请求全部指定 INT8，对照关闭 MixKV。并发 16，每条输入 253、输出 128 token，两端均成功 63/63，共输出 8064 token。

| 指标 | A 原生 INT8 | 同轮全 BF16 | 相对变化 |
| --- | ---: | ---: | ---: |
| 输出 tok/s | 208.0526 | 204.2444 | +1.86% |
| 整批耗时 s | 38.7594 | 39.4821 | −1.83% |
| TTFT P95 ms | 738.355 | 718.141 | +2.81% |
| TPOT P95 ms | 74.736 | 76.733 | −2.60% |

- **短请求达到单轮门槛，稳定优势待证。** 仅有一次 A→BF16 配对。同日 BF16 在 198.64–209.98 tok/s 间波动。独立 trace 显示纯 INT8 decode 每步 8 层共 8 次 BNSD FIA，历史 gather 计数为零。[旧宽分组版本](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174593555) 的 gather 曾占设备算子时间 85.97%，不再用它预测新版收益。
- **混批和长上下文仍缺对照。** 混合 smoke 走旧路径。`burst-schedule` c4 为 64/64、25.37 tok/s，`custom-16384` 仅 c1 单请求，实际输入 15995、输出 32 token，9.74 tok/s。两者均缺同轮 BF16。请求成功数不能推导 Agent 成功率。
- **可直读不代表能多放请求。** [页分配](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L761-L782)按运行时页数另配等形状 INT8 K/V，[prefill](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L1271-L1287) 还写 BF16。按元素字节估算，两套普通 attention K/V 合计约为原 BF16 页载荷的 1.5 倍，未计对齐与其他开销。整卡峰值和可驻留 token 仍待测。

## 起点与分工

历史回归使用 Qwen3.5-4B、单卡 910B4、CANN 9.3.0.P253。多卡先用 4B TP2，部署样例优先 27B TP4，PP/DP/PCP/DCP 均为 1，先用 BF16 权重和激活。沿用 [#35 的版本约定](2026-12-29_mixkv-rsi-pr32-candidates.md)。按提交检出，每条线使用独立工作树，不能把其他候选的未提交改动带入计时。

| 用途 | 仓库与分支 | 固定提交 | 首项交付 |
| --- | --- | --- | --- |
| 共用 vLLM | `wei0py/vllm` · `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | 保持请求协议与页表接口不变 |
| Ascend 共同祖先 | `wei0py/vllm-ascend` · `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | 用于追踪差异，默认关闭融合写入 |
| A1 与固定校准 | vLLM-Ascend · `goal/pr41-a1-a2-mixed-layout` | [`02e457e`](https://github.com/wei0py/vllm-ascend/commit/02e457e0e1709d99bc93dbedacbd7f704b4211a8) | 移植布局生命周期、校准与恢复用例，保持 `split_mixed_layout=false` |
| 任务 5 固定页起点 | vLLM-Ascend · `goal/pr44-tp2-a1` | [`52cb41c`](https://github.com/wei0py/vllm-ascend/commit/52cb41c9606631ecd4dc4f05f446d73ec74deb06) | 基于 `aa70188` 补全组迁移失败协调。保留 `35d72ef` 的 BF16 图，INT8 eager 作数值对照 |
| 任务 2b 单卡起点 | vLLM-Ascend · `goal/pr44-d1-live` | [`9032182`](https://github.com/wei0py/vllm-ascend/commit/903218268e15996dfd2c09fb02aa265a3ebeff14) | 延续 `1ca8239`，仅修单卡常驻预留。容量与尾延迟过关前暂缓并入 TP2 |
| C 后备 | vLLM-Ascend · `cursor/fused-kv-write-probe-a05a` | [`6950d3c`](https://github.com/wei0py/vllm-ascend/commit/6950d3cbab552d6e42df5f93cadce4c60a710d31) | 先对齐 INT8 V 量化舍入 |

四张 NPU 优先用于 4B 固定页验收与任务 5。D1、A2、C、INT4 和其他模型本轮不分配卡时。

## 技术依据与历史修复

### A 的历史故障与 #46、#47 修复结果

**CPU 复现（2026-12-30）。** #42 报告记录了 20 项单测和混批 smoke。[新增单测](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/tests/ut/attention/test_mixed_kv_native_c8.py)覆盖纯 INT8 的单层 prefill/decode。这里检查另一个场景，即已有原生历史的请求在下一步遇到其他布局。

从 `062ec4a` 原样提取[分派与转换函数](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L1438-L1509)、页分配及量化读写函数，用 CPU PyTorch 模拟 8 个独立层，共用一个 step 与请求布局表。设页长 128、4 个 KV 头、头维 256、scale 为 1，旧缓存清零。第 i 层（1–8）原生 K/V 分别填 +i/−i。两请求的累计 query 长度为 [1,2]，序列长度为 [3,1]，页号分别为 0、1。逐层调用 `_native_c8_try_dispatch` 后用 `read_quantized` 读取第一条请求的两行历史，K 和 V 均匹配才计数。

| 同步进入该步的请求 | 旧布局历史匹配层数 | 观察 |
| --- | ---: | --- |
| 原生 INT8 + BF16 | 1/8 | 第一层转换后立即将请求标成 legacy，余下各层跳过 |
| 原生 INT8 + 已采用旧布局的 INT8 | 0/8 | 发现 legacy 请求直接返回，原生历史未迁移 |
| 第一组条件，每层前人为恢复 native 标记 | 8/8 | 仅用于定位请求标记的影响 |

这是分派函数的 CPU 复现，未运行 NPU attention，尚未确认线上输出影响。[请求级布局表](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L685)与逐层执行的转换粒度不一致。现有 `native_c8_history_gathers` 不统计这项转换，不能用于判定混批安全。

1. **A1 单卡恢复通过。** [#46](2026-12-30_mixkv-pr41-a1-a2-910B.md) 覆盖异精度 8 层迁移和正常抢占。[#47](2026-12-30_mixkv-pr44-a1-recovery-a2-screen.md) 关闭拆批后验证了同精度异布局 8 层迁移。在第 5 个 attention 层注入故障时，前 4 层已转换，整批两个请求各抢占一次，重算后与无故障 legacy 对照逐 token 一致。
2. **A2 停止。** 融合子批实现已通过路径校验，但两块交叉筛选均未达标，详见[结果](2026-12-29_mixkv-rsi-int8-graph.md#L166)。保留 A1 作为兼容回退。
3. **固定校准通过单卡离线回归。** 28 条独立长日志与工具任务上，BF16 和 INT8 均完成 28/28，成功 21/28。仍须验证各 rank 的全局 KV 头映射和真实工具调用下的任务质量。校准绑定模型快照，缺参数时首写前回退，存量页不换 scale。

**多卡进展。** [#51](2026-12-30_mixkv-pr44-tp2-a1.md) 已覆盖单 rank 缺参与部分写入故障后的全组恢复。后续改动只对受影响路径做回归。

**暂缓的优化。** #42 已完成预热、索引与 launcher 缓存、纯 INT8 批内 prefill/decode 分派。停止旧 1/2/4/8 组扫描。只有新版长上下文整模画像确认 FIA 限速时，才实现两组各 8 请求切片直写，避免 `torch.cat`。[第六轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587) 的 1654.8→1168.7 µs 仅为单层证据。

### 固定页原生 INT8 图的技术设计

**任务 1 已交付。** `aa70188` 合入 A1 与分片校准，`52cb41c` 补单 rank 失败协调。不要从旧分支重做集成。保留纯 BF16 快路径，INT8 图按真实任务登记和校验，全组成功后才能提交布局。

| 次序 | 可独立提交的改动 | 进入下一步的条件 |
| --- | --- | --- |
| 1. 共存（已验证） | `52cb41c` 上保留 `graph_decode=true`，BF16 走图，原生 INT8 走 eager，关闭 A2 和 D1 | #51 通过 25 个 TP2 用例及页、GDN、单 rank 故障和通信对照；尚无 INT8 图性能证据 |
| 2. 捕获和分派 | 建议新增默认关闭的 `native_int8_graph`，依赖 `graph_decode` 和 `native_int8_decode`。先支持固定页纯原生 INT8 单 token decode，从低并发和可容纳的常用满批开始。为相同形状的两种布局独立捕获、独立索引，禁止复用 BF16 图 | 校准版本、物理布局和页地址有效，无迁移，才允许命中。其余 INT8 形状走兼容的 A1 eager。关闭新开关仍保留 P1 |
| 3. 动态更新 | 捕获前固定 K/V 页、逐层 scale、写槽、输出和 workspace 地址。写入与 BNSD FIA 一起捕获。逐步更新有效行、页表、slot、真实长度和 GDN 索引 | 跨 128/640 边界、页号乱序、长短请求替换和连续增长均与同 scale 的 INT8 eager 对齐。若直接写入无法捕获，先保留 eager，记录首个不支持的算子 |
| 4. 扩展覆盖 | 首批形状通过后按实际未命中 token 数选择小批形状，优先覆盖 Agent 常用的低并发。再评估缓冲复用与减少主机同步，每次只动一项 | 统计有效 decode token 图命中率、端到端耗时、捕获成本和额外显存。若填充行可能覆盖真实页，禁用该形状 |

**实现入口与风险**

- [单卡版 V2 选图](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/model_runner.py#L1099-L1160)拒绝非 BF16。分派前须同时核对请求精度和实际驻留布局，捕获时显式构造原生 INT8 的写入与读取，不能沿用 BF16 合成预热批。复用 [ACL Graph 管理器](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/aclgraph_utils.py#L127-L170)，按格式区分同形状图与资源。地址或校准版本变化则失效重捕获。
- [A 的运行计划](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L953-L996)按当步最大长度裁剪页表，[直读算子](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/paged_c8.py#L116-L151)传入 Python 长度列表。改为固定容量页表缓冲，按实际长度更新有效区。参考 [FIA 任务注册](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/attention_v1.py#L780-L845)接入可更新参数，验证 BNSD 和反量化参数能在回放中生效，防止沿用捕获时长度或上一批的页号。
- [量化执行校验](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/model_runner.py#L919-L942)在回放统计前检查 `attention_layers`，现有回放分支会按 BF16 补记层数和 FIA 次数。仅放宽选图条件可能提前报错或误记格式。保留 eager 校验，图路径按成功回放的图标识和捕获任务清单校验格式、层和写入。区分推算计数与实际设备证据。负例强制错配格式或缺少写入任务，必须在执行前拒绝。独立 profile 加页内容抽查验证 INT8 写入、各卡所有目标层的 BNSD FIA 和无历史 gather。

### C 只修阻塞，B 暂停速度搜索

[最新回传](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8183304796) 中 C 的 INT8 c1/129 已通过，write-on 仍有 2/1024 个 V 码值不符，比例 0.1953% 超过 0.1%。不再排查历史位比较。记录差异元素的输入、scale 和舍入前值，统一参考实现与 Triton 的运算顺序。先过三档 write-on、缓存字节、恢复 K/V 和 FIA 输出，再按完整 decode step 搜索量化、打包和 scatter。未过时保持关闭，禁止放宽门槛。

B（INT4）保留容量候选与长上下文质量复核。CPU 描述符补丁保留，顺序两轮的 2.73% 差值不足以证明收益。两者都不占用首轮独立搜索树。

## D 借鉴 Allotrope，在同一请求内混用 KV 精度

本计划的 D 结合[探索指南](../rsi-exploration-guide.md)中的 D（算子分派）、E（压缩页容量）和封页量化建议。借鉴 [Allotrope 的共享存储](https://arxiv.org/html/2612.14202v1#S5.SS2)与[异构 attention](https://arxiv.org/html/2612.14202v1#S5.SS3)。H100 的算子切换点、容量倍数和加速比不作为 910B 的配置或验收值。

**首个策略将已封口的历史块转为 INT8，未封口的尾块保留 BF16。** [已有实测](2026-12-26_mixkv-v0.35_910B实测.md#L151-L185)验证了不同请求同一步混批、`auto` 在线降档和 packed 混批功能。现有[调度器](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/core/mixed_kv_scheduler.py#L83-L137)按请求选择格式。一次请求内的不同历史块共享同一个 query 的 softmax 分母，这部分仍待实现。

### D1 单卡已复用物理页，下一步消除重复常驻分配

**[#52 等显存对照](2026-12-30_mixkv-d1-live-910B.md)未通过容量目标。** `9032182` 的 `shared_page_pool` 默认关闭。A 仍在 decode 时 B 复用了 A 释放的 10 对页，取消后复用 5 对。等显存 16×1850 入、32 出的固定页 / D1 峰值分配为 12.29 / 12.31 GiB，峰值驻留 24,050 / 18,500 个 prompt token，吞吐 2.46 / 2.33 req/s，整请求 P95 6.50 / 6.86 s。16 个输出全部一致。

- 先改分配。固定页 hybrid 用互斥块号让 attention 与 GDN 共用物理区，另有 INT8 sidecar。D1 已去掉全量 sidecar，但 attention 池约 20 MiB/全局块和 GDN 约 19–20 MiB/全局块各自常驻。先共享互斥槽位或对 GDN 做紧凑映射，验证无别名冲突和存量请求污染。
- 将回退半页预留、chunked prefill 峰值和同步开销分项记录。首个提交保留回退保障和同步栅栏，避免同时改多个变量。若仍受预留限制，再单独试有限恢复池与原始输入重算，计入重算和排队。仅在能证明最后一次设备访问结束后，才以事件替代逐步全设备同步。
- 先按 #52 同输入、同调度、近似等实测峰值重做修复前后与固定页对照。分别报可用全局块数、峰值驻留 prompt token、P95、抢占、重算与页复用。固定页原先 80 块、D1 原先 61 块，修复后重新按字节调平。驻留和尾延迟都改善且输出正确后，才评估 D1 接入 TP2 与 D2。8B 无 GDN，不能替代这项 4B 验证。

### D2 封页转换与 LSE 合并

1. D1 读写正确后，先在同步调度步内把已封口的 BF16 块转换到 INT8。目标页就绪后发布映射，旧页最后一次读取结束后才回收。覆盖取消、抢占和块复用。异步转换留到同步版本正确且转换开销值得优化时再做。
2. 对同一 query、同一 head，历史和尾块分别返回局部输出 `O_f` 与逐行 `ℓ_f = logsumexp(scores_f)`。令 `m = max_f ℓ_f`，以 FP32 合并 `O = Σ exp(ℓ_f−m) O_f / Σ exp(ℓ_f−m)`。统一缩放、位置、因果掩码与行顺序，确保当前 token 恰好参与一次。空分组跳过，只有一组时直接返回。
3. [第五轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8180329463) 的 LSE 探针因期望一维而传入三维报错。先确认两种读路径都能提供真实、同口径的 LSE，再按行对齐输出与 LSE，评估复用 [`npu_attention_update`](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/utils.py#L807-L827)。若接口不支持，停在 D1，禁止直接相加或把拆批成功记为合并成功。
4. 在 127/128/129、639/640/641、空尾块及长上下文上，对照**相同量化值**拼成的稠密参考，验证每个请求和每个头。再用全 BF16 评估量化带来的任务质量差。计时包含封页、两次 attention、合并和同步，单报封页步 P95。

### D3 在 910B 上选择 prefill 与 decode 算子

先复用 A 的单 token 原生直读。对多 token prefill 比较直读与有界工作区分块反量化，复用原生算子。建议从每请求 1、2、3、4、8、16 个 query token 起测，分上下文长度与并发统计完整 step、TTFT、TPOT 和峰值显存。只对稳定胜出的区间启用分派，其他形状保留已验证路径。单独记录反量化后写回 HBM 的字节，避免计算加速被数据搬运抵消。

### D4 让 Harness 提供策略信号

以 `A(b,g)=f` 表示逻辑块 b 在层组 g 的实际格式。先只搜索历史块边界与 BF16 近期窗口，再按证据扩展层组、KV 头或 K/V 独立精度。[K-only / V-only 试验](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8179557069)只用于误差归因。

- 建议在现有策略入口增加只读 `observe`，接收难度、消息或工具片段边界、生命周期和页池水位。分数采集若引入额外计算，单独计时。Harness 提供标签与精度约束，后端将其映射到块，按能力执行 `convert`。以上接口均为提案。
- 首批对照固定窗口与语义策略。后者保留关键指令、近期上下文和难题所需的 BF16，优先压缩已完成步骤的长工具输出。跨语义边界的块按较高精度处理。显式 BF16 请求不降档。已压缩历史若需恢复原精度，必须从原始输入重算并计入耗时。跨轮 KV 复用需另行验证。

## 复验与停止条件

**每个 TP 分开验收，使用相同卡组、预算及请求轨迹。** 下表为任务 5 的技术归因对照。B1 原生受限图可按需补测，与本轮固定测的 B1-eager 区分。图对照均用同步调度、关闭前缀缓存、保留 `FULL_DECODE_ONLY`。部署结论以本轮执行单的 B0 为分母。

| 配置 | 主要比较 | 要回答的问题 |
| --- | --- | --- |
| 原生全 BF16 图，关闭 MixKV | 与 P1 比 | 集成后框架还有多少额外开销 |
| P1 纯 BF16 图 | 与原生 INT8 图比 | 同模式下改变 KV 精度是否有效 |
| A1 纯 INT8，关闭 INT8 图，走原生 eager | 与原生 INT8 图比 | 只切换 INT8 图有多少收益 |
| 原生 INT8 图 | 与原生全 BF16 受限图比 | 相同调度和前缀限制下的服务表现如何 |

1. **先确认执行路径。** 单层验证长度更新和量化写入，再上整模。冻结相同输入、scale 和采样，逐层核对写入页、当前 token、跨页边界及贪心输出。单独报告符合条件的 decode 步命中率和全部 decode token 覆盖率，包括末批回退。遇到错图、错页或只看见推算计数，停止性能搜索。
2. **判定是否追平。** 同卡同预热，关闭 trace 和 profiler。先筛选，再对入围的 INT8 图与 P1 做至少 6 个预先约定的独立交叉块，交替 ABBA 和反序。每块按两组吞吐几何均值之比取对数，算单侧 95% t 下界再取指数。每轮 63 个请求不作独立重复。下界 ≥0.95 判为追平，>1 才宣称稳定领先该对照，TTFT/TPOT P95 配对汇总退化均须 ≤5%，另列最差轮。以 #43 均值换算，约 510 tok/s 仅作 4B 单卡 c16 排查参考，验收分母必须来自同轮。此项仅用于技术归因，启动混精以本轮固定精度门槛为准。若未追平，按 profile 中的图外同步、参数刷新、写入或 FIA 耗时选最大项，每次只改一项。
3. **混批与容量分开。** 在集成版上统计真实混批退图和迁移开销，A2 保持关闭。若主要损失来自整批退图，另做限制等待时间的同精度组批，保留公平性与超时回退，计入排队及 TTFT。不能只看满批吞吐。4B D1 先按 #52 的 1,850 入、32 出复验，过关后再以约 16k 实际输入尝试 c16，报告可驻留 token、抢占和峰值。满载失败则报告容量边界并按共同可行并发测速度。计入图工作区和捕获占用，禁止靠减少 BF16 对照预算制造收益。
4. **按任务分布选图。** [#50](2026-12-30_mixkv-agent-baseline-bf16-tp2.md) 的串行 decode 为 c1，探针覆盖 c1–8。先覆盖小批与 c16，对实际未命中 token 单列。8B 重新采集，不沿用 4B 分布。

## Co-RSI 后续搜索方法（本轮不执行）

沿用[首轮工作区流程](2026-12-28_modelarts-mixkv-rsi-round1.md)和[探索指南](../rsi-exploration-guide.md)。首轮自动化未跑通，先确认实际导入路径与候选 SHA，运行 `corsi doctor`、`corsi plan`、`corsi evaluate`。基线可复现后再用 `corsi run` 和 `corsi report`。评测脚本、门槛、采样参数、模型快照、校准集和留出集在搜索工作树外冻结。

- **评估。** 每条树每轮扩展 2–3 个可独立回退的子提交。按父版→候选→候选→父版同卡交叉计时，同轮另跑全 BF16。计时关闭 trace 和 profiler，独立取证。用 [`mixed-3way`](../../dataset/mixkv-perf/README.md) 显式指定 c16 固定精度对照，A 加测真实 16k 输入，c4 突发流检查短请求回归。固定各档请求数和生成长度，分开报吞吐、TTFT/TPOT P95、峰值显存、错误与回退。
- **先验正确性。** 崩溃、OOM、错页、未命中目标路径、质量或尾延迟超限均不得晋级。设备中断、日志缺失标记为缺证。对同一父版做重复计时估计波动，候选提升超过该波动且独立复验同向才保留。连续两轮无改善或卡时用尽时停止，保留最后通过者。
- **分树评分。** 令 p 为父版、c 为候选。A 的纯 INT8 与混批分别按整模吞吐 Q 计算 `(Qc−Qp)/(Qc+Qp)`。原生 INT8 图先过上述门槛，再按 TPOT 评分。C 使用完整 step 耗时，均按 `(Tp−Tc)/(Tp+Tc)` 计分。D1 按等显存、同延迟上限下的持续达标到达率使用吞吐公式。D2 先过数值门槛，D3 按整步耗时、D4 按质量受约束的平均任务耗时使用时间公式。仅在同负载、同阶段内排序。峰值吞吐、单层微秒和等显存容量分别报告，不跨树合分。

## 组合与最终验收

先按本轮执行单验收固定页 INT8。D1 通过任务 2b 后才允许单独开关比较 eager 与图的容量和耗时。混批额外核对排队、图回退和重算。A2、C 继续关闭，不把单项加速相乘。切换策略时旧请求沿用兼容路径至结束。历史对照见[性能对照](../性能对照.md)。

最终在同一模型、显存预算和任务流上，对照优化后的全 BF16、固定低精度和 Harness 按难度选档。通过 `kv_cache_precision` 传递精度，用 trace 核对实际执行。按任务 ID 配对统计完成数、成功数、成功转失败和平均端到端耗时，计入全部模型请求、工具、重试与失败。沿用指南，**建议将平均耗时降低至少 10%**，成功率差（候选减 BF16）的单侧 95% 置信下界不低于 −2 个百分点。现有 [28 题](../../dataset/harness/README.md) 只作回归，最终使用独立留出集。若证据不足，保持 BF16 默认值。

每轮回传父子 SHA、实际构建、开关、数据版本、复跑命令、逐轮数字、失败原因、卡时及回退方式。新增实测同步更新[性能对照](../性能对照.md)与[项目进度](../进度.md)。

## #47–#49 的结果与决策

| 原任务 | 已交付的证据 | 决策 |
| --- | --- | --- |
| [A1 恢复与校准](2026-12-30_mixkv-pr44-a1-recovery-a2-screen.md) | 910B4 单卡整批重算与同精度迁移通过，离线成功数均为 21/28 | 进入 TP2 集成，保留单卡用例作回归 |
| [A2 限量筛选](raw/2026-12-30_pr44-a2-screen-abba-baab.json) | `7959631` 修复 smoke，8 层融合校验通过，16 次 FIA，无迁移。ABBA / BAAB 吞吐比分别 0.8584 / 0.8529，TTFT P95 比 1.2506 / 1.2662，TPOT P95 比 1.1622 / 1.1623 | 两块均未达到吞吐比 ≥0.95 且两项延迟比 ≤1.05 的要求。本版默认关闭，不再计时 |
| [4B TP2 BF16 图](2026-12-30_mixkv-tp2-p1-bf16-graph.md) | `35d72ef` 最终 r3 配对，P1 / 原生为 665.22 / 663.27 tok/s，TPOT P95 为 22.13 / 22.21 ms，TTFT P95 +2.22%。每卡 c16 命中 375/375，有效 token 覆盖率 99.41%，8,580 次 HCCL 顺序一致 | r3 基本持平，可作集成起点。r1、r2 使用精简前版本，不能合并计算稳定收益 |
| [D1 与 27B 预算](2026-12-30_mixkv-d1-shared-page-pool-27b.md) | 4100 单元 CPU 模型下，固定双份、BF16、稳态 INT8 分别容纳 10、16、32 个 16k 请求。预留完整回退空间后，INT8 的预算回到 BF16 水平 | 预算模型阶段完成。实机必须计入 prefill 峰值、回退预留和图池，尚无容量翻倍证据 |

**[#46 历史对照](2026-12-30_mixkv-pr41-a1-a2-910B.md)。** `5af3d99` 的 `mixed-50` c16 共 12 次运行，6 个相邻配对组成 3 个完整交叉块。按原始吞吐复算，A2 与 BF16 的几何均值为 178.40 与 209.96 tok/s。比值为 0.8497，按 6 对得下界 0.8379，按 3 个完整块得约 0.8372。六对中吞吐比最高仅 0.8601。剔除首对仅作敏感性分析，吞吐比仍为 0.8540，TTFT/TPOT P95 分别高 25.0%/18.1%。A1 只有两次约 96–97 tok/s，保留为正确性回退。纯 INT8 的 202.99 tok/s 来自另一负载，无同轮对照。

保留[原始摘要](raw/2026-12-30_pr41-a1-a2-mixed50-cross-blocks.json)。下一轮只在新组合上做增量验证。若真实任务中混批退图占主导，优先实现有等待上限的同精度组批，统计排队、超时回退与短请求 P95。

## 本轮执行单｜4B 固定页 INT8 KV

**待启动。** 4 张 NPU 同时推进现版复验与 INT8 图开发。固定精度通过后才开 4B 请求级混精，再评估其他模型。暂停全长度扫描、8B、27B、INT4、D1 和 D2。本轮只用下表，后文的 8B 文献设计供以后参考。

### 先锁定版本与复现条件

- 评测入口来自已合入 main 的 [#53](https://github.com/wei0py/MixPrecision/pull/53)，用 [dataset/run_eval.py](../../dataset/run_eval.py) 的 `kv-eval` 和 `kv-compare`。旧 `mixkv-perf` 仅供历史复现。
- 基线用 vLLM `08bdd90` 和 [Ascend #8](https://github.com/wei0py/vllm-ascend/pull/8) `52cb41c`。冻结 Qwen3.5-4B 快照、BF16 权重与激活、固定校准文件和每卡显存预算。关闭 A2、D1 和混精策略。
- **16K c8 的约 1.68× 仅为待核实反馈。** 先收齐原始两端 JSON、代码、TP、BF16 分母、实际输入输出、并发、请求数、前缀与调度、图命中、抢占及吞吐定义。原条件与 S3 相同则复用首轮记录，不同则单列原样复现。缺原始配置时只报告新测值。[#51](2026-12-30_mixkv-pr44-tp2-a1.md) 的 15,995 入、32 出为正确性证据。

### 五个固定场景

保留原编号，S1 改为 c32。以服务 usage 核实实际长度，固定输出 1,024 tokens。每个场景独立报告。下表请求数为每组单轮初筛建议值，另做等量预热，不能把请求数当独立重复次数。

| 场景 | 输入 | 并发 | 请求数 | 用途 |
| --- | ---: | ---: | ---: | --- |
| S3 | 16,384 | 8 | 32 | 主验收，复核吞吐、TTFT、TPOT 和执行路径 |
| S4 | 16,384 | 16 | 32 | 当前 MixKV BF16 图的批次上限，检查扩展性 |
| S5 | 32,768 | 8 | 32 | 固定并发，把历史翻倍，核实收益能否延续 |
| S1 | 16,384 | 32 | 64 | 容量、排队、退图与抢占，替换原短输入点 |
| S2 | 16,384 | 1 | 4 | 只查串行延迟和回退，逐请求列值，不据此判定 P95 或要求吞吐领先 |

16K 组服务总窗口至少 17,408，32K 组至少 33,792。各组如实填报服务窗口，同点各路径一致。S1 的服务设置 `--max-num-seqs 32` 或更高，各对照一致。先核对可用页数、图池与最紧张 rank 的物理余量。容量不足、OOM、拒绝或截断如实报告，不能缩短输入冒充通过。

**S1 单列。** 客户端 c32 可被调度成多个小批。[当前选图代码](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/worker/v2/model_runner.py#L1205-L1241) 对实际批次超过 16 的 MixKV BF16 解码退回 eager。记录实际批次分布、满批与末批、回放 token 占比、退图原因、排队、抢占及重算。I2 未覆盖 32 时仍跑同一负载，标明回退。只在有真实回放证据的批次上归因图收益。

### 四张 NPU 的分工

先确认原始 TP 和卡间拓扑。下列编号均为逻辑卡位，TP2 选择互联匹配的两卡。未确认原始 TP 时，先按 TP1 初筛并明确标记。每个点的候选与分母在相同卡组轮换，避免拿不同物理卡上的绝对吞吐直接相除。

| 阶段 | NPU 0 | NPU 1 | NPU 2 | NPU 3 |
| --- | --- | --- | --- | --- |
| TP1 起步 | S3 → S2 | S4 → S1 | S5，完成后释放 | 开发 I2，单卡写入与图验证 |
| TP2 联调 | 0/1 成组，补 S3 基线 | 与 0 同组 | 2/3 成组，工程验证 | 与 2 同组，验证跨 rank 回退 |
| 候选冻结 | 原卡复验 S3、S2 | 原卡复验 S4、S1 | 原卡复验 S5 | 质量回归或空闲 |

- **若原结果为 TP2**，直接按两对卡分工。0/1 依次测 S3、S4、S5、S1、S2，2/3 并行开发。候选冻结后在 0/1 按同一矩阵复验，2/3 做质量和故障测试。TP1 路线另在 0/1 补 TP2 S3 配对与正确性。不同 TP 分开出表。
- 只有整组卡释放后才切换任务。S2 只作一次简短检查，不跑交叉块。不同服务独立绑定卡、端口和结果目录。计时避免其他任务争用主机或通信资源，关键点在同等背景负载下交叉复验。

### 对照与验收

| 组别 | 服务配置 | 客户端 policy |
| --- | --- | --- |
| B0 | 关闭 MixKV，原生 BF16 最优部署设置，最终分母 | native |
| B1-eager | 关闭 MixKV，BF16 eager，匹配 I1 调度与前缀限制 | native |
| B2 | MixKV 固定页 BF16 图，按实际命中记录 | bf16 |
| I1 | A1 固定页原生 INT8 eager | int8 |
| I2 | 只启用新增固定页 INT8 图开关，缺图回退单列 | int8 |

1. **现版与开发并行。** 现版先测前四组，I2 开发见下文。候选冻结后在同一候选提交上复测四个对照并加入 I2。沿用相同请求指纹、卡组、并发、请求数、预热和服务预算。I1/B1-eager 看 eager 下固定 KV 路径差异，I2/I1 看图收益，I2/B2 看同模式精度差异。B0 与 B2 的差异同时包含调度和前缀配置，按需补 B1 原生受限图作归因。
2. **先取证。** INT8 必须确认 8 层真实写入、FIA 直读、无历史 gather，图与同 scale 的 eager 对齐。固定校准集独立于长上下文质量留出集。按任务 ID 对照 B0，记录成功翻转和失败。显式 BF16 不降档。
3. **再计时。** 关闭 trace 与 profiler，分报全请求输出 tok/s、稳态解码吞吐、TTFT/TPOT P95、端到端耗时、失败数、达标请求/s 和每卡物理峰值。全请求吞吐按完成输出 token 总数除以含排队及排空的墙钟时间。稳态指标另取引擎记录。固定页保留 BF16 底座和 INT8 附加页，不按位宽推算容量。初筛后冻结候选和确认轮次。
4. **阶段门槛。** I1、I2 都可入围。S3 相对 B0 的全请求吞吐目标 ≥1.20×，按上文至少 6 个独立交叉块计算单侧 95% 下界，须 >1，TTFT、TPOT P95 退化各 ≤5%。S4 或 S5 至少一个复验领先。TP2 需补正确性及 S3 同卡对照，不能用 TP1 的收益代替。任务成功率差单侧 95% 下界 ≥−2 个百分点。缺证据时继续保留 BF16，24/28 题只作回归。通过后才开 4B 混精，先比较请求级路由和同精度组批，再看 Harness 整题耗时。

### 单点预览

从仓库根目录运行。按上表填 INPUT、C、COUNT、ARM 与 POLICY，WINDOW 填服务实际总窗口，OUT 每轮换文件。先预览，移除 `--dry-run` 才会请求已启动的服务。开关由服务端配置。

```bash
python3 dataset/run_eval.py --suite kv-eval --model "${MODEL:?}" \
  --snapshot "${SNAPSHOT:?}" --hardware "${HARDWARE:?}" --tp "${TP:?}" \
  --build "${BUILD:?}" --config "${CONFIG:?}" --base-url "${BASE_URL:?}" \
  --tag "${ARM:?}" --policy "${POLICY:?}" --seed 910 --warmup 1 \
  --contexts "${INPUT:?}" --output-tokens 1024 --concurrency "${C:?}" \
  --max-model-len "${WINDOW:?}" --count "${COUNT:?}" \
  --output "${OUT:?}" --dry-run
```

## 任务 5｜并行开发固定页 INT8 图

**vLLM 核心保持 `08bdd90`。** 沿用已有请求字段、逻辑块到内核页的映射和 TP 通信接口。[vLLM #1](https://github.com/wei0py/vllm/pull/1) 只补映射测试。改动放在 vLLM-Ascend 的独立分支中，默认关闭，可单独回退。

### 开发顺序

从 [Ascend #8](https://github.com/wei0py/vllm-ascend/pull/8) 的 `52cb41c` 开始。当前[选图条件](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/worker/v2/model_runner.py#L1205-L1241)要求固定页、纯 BF16、无迁移、实际批次 ≤16 且每请求解码一个 token。[回放统计](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/worker/v2/model_runner.py#L962-L972)会补记 BF16，不能只放开精度判断。

1. **捕获与分派。** 在 [配置](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/ascend_config.py#L666-L686) 增加默认关闭的原生 INT8 图开关。用 [V2 图管理器](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/worker/v2/aclgraph_utils.py#L87-L214) 按精度隔离图、地址和工作区。首版只支持纯 INT8 固定页单 token decode，保留 BF16 图和 INT8 eager 回退。
2. **写入与读取。** 将[量化写入与页表计划](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/attention/mixed_kv.py#L1371-L1458)和 [BNSD FIA](https://github.com/wei0py/vllm-ascend/blob/52cb41c9606631ecd4dc4f05f446d73ec74deb06/vllm_ascend/attention/paged_c8.py#L116-L151)一起捕获。动态更新长度、页表、slot、有效行与 4B GDN 索引，按捕获任务校验实际格式。任一 rank 缺图或参数无效时执行前全组回退，部分写入失败沿用全组作废重算。
3. **改后验收。** 先验实际批次 8，再覆盖 1、16。32 仅在缓冲、图形状与内存校验通过后开放，超限必须安全退回。与同 scale INT8 eager 逐 token、逐页和逐 rank 对齐，覆盖 128/640 边界、换请求、末批、缺图与单 rank 失败。查真实写入、FIA、无历史 gather、HCCL 顺序和图覆盖。通过后按本轮五个场景复测，不因缺少 c32 图而取消 S1。

### 暂缓 · 任务 2b，单卡 D1 容量

从 [Ascend #9](https://github.com/wei0py/vllm-ascend/pull/9) 的 `9032182` 开始。只改 attention 与 GDN 的重复常驻分配，先共享互斥块槽位或压紧 GDN 映射，保留回退预留。按 [#52 原始负载](2026-12-30_mixkv-d1-live-910B.md)重跑 4B 单卡 eager，16 请求各 1,850 入、32 出，对照固定页、原 D1、修复版，调平实测峰值。输出一致、复用与回退安全、驻留 token 高于固定页且 P95 更低后，才考虑 TP2 与 D2。8B 无 GDN，不能替代这里的回归。

### 后续依赖

- **E3 → E4 / 任务 6。** 4B 固定页 INT8 验收后，用通过的 I1 或 I2 作固定精度对照，按难度和任务类型记录成功转失败、失败转成功、输出长度、重试和耗时。复用 [#50 runner](../../dataset/harness/run_local_agent_baseline.py)，在独立提交增加逐请求精度传递及实际执行回传，保持旧的工具规则与评分。比较纯压力策略与 Harness 难度加压力策略。最终用独立留出集分别对 B0 和质量达标的最佳固定精度，计入排队、工具、失败、重试和恢复。
- **其他模型。** 4B 请求级混精与 Agent 收益验收后再排 8B 和 27B TP4。每个模型重新校准与建基线，单独报告。
- A2 本版停止。INT4、C 的写入优化、D2 封页转换、64K 扩展和真实 Agent 回放均不进入首批现版本计时。

## #50–#52 归档

| 原任务 | 证据与边界 | 处理 |
| --- | --- | --- |
| 1 · [4B TP2 A1](2026-12-30_mixkv-pr44-tp2-a1.md) | #51 最终 `52cb41c`，96 项 CPU 测试、25 个 TP2 对照用例。9 场景 × 2 rank 的页和 GDN 对齐，单 rank 注入后整批重算对齐，两卡各 2,156 个 HCCL 事件顺序一致 | 实机验证完成，待验收。固定页任务 5 可从该提交继续 |
| 2a · [D1 单卡](2026-12-30_mixkv-d1-live-910B.md) | #52 `9032182`，真实复用、取消、抢占、预留不足回退通过。等显存峰值驻留仅为固定页的 76.9%，尾延迟也未改善 | 停止当前版本计时，转 2b。D1 合入 TP2 与 D2 暂缓，不阻塞固定页任务 5 |
| 4 · [4B Agent 回归](2026-12-30_mixkv-agent-baseline-bf16-tp2.md) | #50 `35d72ef`，MixKV BF16 图开 trace，完成 24/24、成功 15/24、平均 0.3619 s。离线直连和 Pi 均完成 28/28，分别成功 21/28 和 23/28 | 归入 B2 功能回归。保留原数据，不能代替 B0、8B 或最终留出集 |

## 附录｜8B 文献对照和后续压力评测（暂缓）

以下是其他模型阶段的预案，本轮不启动。固定长度用实际 token 数，1K = 1,024。先跑 4K + 4K 和 16K / 31K + 1K，再补齐曲线。前者看持续解码，后两点看历史增长对每步读 KV 和驻留量的影响。按相同输入、输出、并发逐点配对，不把各档吞吐混成一个均值。

| 用途 | 输入 | 输出 | 如何解释 |
| --- | ---: | ---: | --- |
| 接口冒烟 | 256 | 128 | 验证长度与流式响应，不用于性能结论 |
| 持续生成 `sustained` | 4,096 | 4,096 | 对齐 [Allotrope 表 4](https://arxiv.org/html/2612.14202v1#S7.T4) 单轮长度，关闭前缀缓存 |
| 历史扫描 `history` | 4,096 / 8,192 / 16,384 / 24,576 / 31,744 | 1,024 | 本项目设计。固定输出，观察 TPOT、抢占和容量拐点 |
| 长生成 `generation` | 24,576 | 8,192 | 与同输入的 1,024 输出配对。固定生成到窗口上限，仅测压力 |
| 扩展组 `extended64` | 64,512 / 57,344 | 分别 1,024 / 8,192 | 两档总长均为 65,536，独立建 B0，禁止与原生组混算 |

- [模型卡](https://huggingface.co/Qwen/Qwen3-8B#processing-long-texts)给出的原生窗口为 32,768，包含输入、模板、思考和答案。以分词后长度及服务 usage 核对，不截断。64K 仅在验证 YaRN、服务窗口、后端兼容、显存与长文质量后开启。记录位置编码参数，补同配置的短请求回归。
- 按[模型配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)估算，BF16 KV 每 token 为 2 × 36 层 × 8 头 × 128 维 × 2 字节 = 144 KiB。32K / 64K 单请求全模型约 4.5 / 9 GiB，未含权重、分页和工作区。每档先 c1，再逐步试 c2、c4、c8、c16。以最紧张 rank 的实测峰值为准。无法容纳时报告边界，仅在共同可行点比速度。
- Allotrope 表 4 用 Qwen3-32B-FP8、c24/64/80。保留 B0 最优配置，另建只关前缀缓存的原生对照，与同时关闭异步调度的 B1 分开。论文并发仅在资源允许时单列，优先对齐首次抢占前后的压力。共享前缀另测，记录命中与重算。

### 真实负载与合成压力分开报告

1. **推理题。** [Downshift §4.1](https://arxiv.org/html/2612.18060v2#S4.SS1) 使用 Azure Code 和 BurstGPT 的到达时序，输入取自 MLPerf DeepSeek-R1 题目，Qwen3-8B 贪心生成，遇 EOS 停止，最多 8,192。保留真实长度分布并报告截顶率。固定 24K + 8K 只借用输出上限。
2. **多轮上下文。** [Allotrope §7](https://arxiv.org/html/2612.14202v1#S7) 回放 610 个 Codex SWE-bench Pro 会话，平均 15.6 轮、58.5K tokens，最长 64K，按泊松过程启动会话。58.5K 是会话统计，不能据此给每轮填入 58.5K。按会话峰值上下文分 ≤16K、(16K,32K]、(32K,64K] 桶，记录每轮完整输入、新增输入、可复用与实际命中前缀、输出、工具等待和整题耗时。超窗会话单列数量与占比，不裁短后计入原生组。
3. **闭环回放。** 参照 Downshift 的 FreeInference 负载，保留子会话与前缀结构，每轮等上一轮响应返回并经过工具等待后发出。36 分钟中按到达时间剔除前 4 分钟。真实回放和自然结束的推理题需要独立数据与入口，定长脚本、静态共享前缀和固定突发均只作合成诊断。
4. **压力标定。** 论文用原生 FP8 首次抢占率。本项目按每种负载单独找 B0 BF16 首次抢占的到达率 λ，先超时延则另记 SLO 边界。未见抢占不推算 λ。冻结同一时序，用 λ、1.1λ、1.2λ 三阶回放，每阶 1,000 秒，仅统计本阶 300 秒后到达的请求，另加 0.8λ 作低压参考。固定请求数的均匀流和突发流只用于筛选。

### 后续容量与 Agent 验收

- 默认 TTFT ≤2 s 且平均 TPOT ≤100 ms，达标率按全部到达请求统计，超时、失败计未达标。另报达标请求/s、排队、抢占、重算、前缀命中、物理显存及实际图覆盖。单次最高达标点只作筛选。
- 固定并发按上文 6 个以上独立交叉块核验。容量单列，等总显存且联合达标率 ≥90%、队列不持续增长，建议可持续到达率提高 ≥20%。最终 Agent 平均耗时下降 ≥10%，成功率差单侧 95% 下界 ≥−2 个百分点。24/28 题仅做回归。

**#45 使用约定。** [并发扫描脚本](../../dataset/mixkv-perf/run_batch_sweep.py)默认已包含 c24/c32。日常扫描显式传 `--batch-sizes 1,2,4,8,16`，只测 c16 时传 `--batch-sizes 16`。高并发容量专项另传 `--batch-sizes 24,32`，服务设 `--max-num-seqs 32` 或更高，先确认显存足够。P1 当前按实际 decode 批次判断，超过 16 条会回退 eager。按 trace 区分满批、末批和排队，不把客户端并发当成图命中证据。
