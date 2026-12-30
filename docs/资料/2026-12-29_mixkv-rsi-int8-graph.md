# MixKV RSI 执行计划｜多卡 BF16 与原生 INT8 图回放

更新于 2026-12-30 · [项目进度](../进度.md) · [性能对照](../性能对照.md) · [#35 的 910B 记录](2026-12-29_mixkv-rsi-pr32-910B.md)

**#45 和 #46 已合入 main。** [任务与依赖](2026-12-29_mixkv-rsi-int8-graph.md#L179)以 4B TP2 原生 BF16 对照和受限 P1 为主线，单卡并行补 A1 异常恢复、A2 新版筛选及 D1 页回收。多卡 BF16 无需等待 A2 验收。通过 A1 与多卡 P1 后再接各卡 INT8 图。参见[多卡部署计划](2026-12-30_mixkv-tp-graph.md)。多卡 MixKV 仍待实现，未启动 Co-RSI。

## #43 确立了 BF16 图回放基线

[910B4 报告](2026-12-30_mixkv-pr41-p1-bf16-graph.md) · [P1 后端 PR #6](https://github.com/wei0py/vllm-ascend/pull/6) · [A 后端 PR #5](https://github.com/wei0py/vllm-ascend/pull/5)

同卡、同模型、`mixed-3way` c16，按原生→P1→P1→原生运行。每轮 63/63 请求成功，计时关闭 trace。**两端均为 BF16 图回放。**

| 两轮均值 | P1 开启 MixKV | 原生 BF16 关闭 MixKV |
| --- | ---: | ---: |
| 输出 tok/s | 536.55 | 537.52 |
| TPOT P95 ms | 27.90 | 27.74 |
| TTFT P95 ms | 509 | 533 |

P1 达到原生图吞吐的 99.8%，独立 profile 的 Computing 为 73.86%。报告中 0.9655 是两组成对 TPOT 比（原生/P1）的单侧 95% 下界，仅适用于该指标。独立 trace 中 138/138 条纯 BF16 c16 decode 记录命中图，混合格式回退 eager。逐 token 对照覆盖换请求和跨页。首版阶段目标已满足，多机稳定性、真实混批性能和 Agent 收益仍待验证。

#42 的纯 INT8 只在 eager 下与 BF16 配对。不能把两份报告的吞吐相除来估算图加速或 INT8 损失。**下一轮以同轮 P1 为精度对照，同时保留关闭 MixKV 的原生 BF16 图作为最终服务对照。**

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
| A1/A2 | vLLM-Ascend · `goal/pr41-a1-a2-mixed-layout` | [`5af3d99`](https://github.com/wei0py/vllm-ascend/commit/5af3d997ec85a2a0ca6f8a73adb1480e3c5fa328) / [`5e5545e`](https://github.com/wei0py/vllm-ascend/commit/5e5545e09ae151077c2bc8bfaf4e54747304368a) | 前者为 910B 参考，后者为待筛选的融合候选。两者均基于 #42 的 `062ec4a` |
| P1 / 集成起点 | vLLM-Ascend · `goal/pr41-p1-bf16-graph` | [`27a50dd`](https://github.com/wei0py/vllm-ascend/commit/27a50ddb20720cb141f81aa424fd1db93e410675) | 基于 `624d2b7`。冻结 BF16 图，独立分支引入修复后的 A |
| D 请求内异构 KV | vLLM-Ascend · 从 A1 独立检出 | [`5af3d99`](https://github.com/wei0py/vllm-ascend/commit/5af3d997ec85a2a0ca6f8a73adb1480e3c5fa328) | 复用 A1 生命周期与固定校准，先关 A2。接入 D1 前先过失败重算 |
| C 后备 | vLLM-Ascend · `cursor/fused-kv-write-probe-a05a` | [`6950d3c`](https://github.com/wei0py/vllm-ascend/commit/6950d3cbab552d6e42df5f93cadce4c60a710d31) | 先对齐 INT8 V 量化舍入 |

建议按总卡时分配 **多卡基线与 P1 30%、A1/A2 收尾 10%、D1 20%、多卡 INT8 图 30%、Agent 10%**。#46 仅保留新增代码验证和必要的质量回归。节省的卡时转给 D1 和 TP。多卡 BF16 图可独立推进。C 暂停计时。

## 下一批代码改动

### A 的历史故障与 #46 修复状态

**CPU 复现（2026-12-30）。** #42 报告记录了 20 项单测和混批 smoke。[新增单测](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/tests/ut/attention/test_mixed_kv_native_c8.py)覆盖纯 INT8 的单层 prefill/decode。这里检查另一个场景，即已有原生历史的请求在下一步遇到其他布局。

从 `062ec4a` 原样提取[分派与转换函数](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L1438-L1509)、页分配及量化读写函数，用 CPU PyTorch 模拟 8 个独立层，共用一个 step 与请求布局表。设页长 128、4 个 KV 头、头维 256、scale 为 1，旧缓存清零。第 i 层（1–8）原生 K/V 分别填 +i/−i。两请求的累计 query 长度为 [1,2]，序列长度为 [3,1]，页号分别为 0、1。逐层调用 `_native_c8_try_dispatch` 后用 `read_quantized` 读取第一条请求的两行历史，K 和 V 均匹配才计数。

| 同步进入该步的请求 | 旧布局历史匹配层数 | 观察 |
| --- | ---: | --- |
| 原生 INT8 + BF16 | 1/8 | 第一层转换后立即将请求标成 legacy，余下各层跳过 |
| 原生 INT8 + 已采用旧布局的 INT8 | 0/8 | 发现 legacy 请求直接返回，原生历史未迁移 |
| 第一组条件，每层前人为恢复 native 标记 | 8/8 | 仅用于定位请求标记的影响 |

这是分派函数的 CPU 复现，未运行 NPU attention，尚未确认线上输出影响。[请求级布局表](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L685)与逐层执行的转换粒度不一致。现有 `native_c8_history_gathers` 不统计这项转换，不能用于判定混批安全。

1. **A1 已实现，待补异常恢复。** [#46](2026-12-30_mixkv-pr41-a1-a2-910B.md) 在 `5af3d99` 上观察到原生 INT8 遇 BF16 时 8 层均迁移，取消复用、长历史及一次正常抢占已回归。强制迁移失败后的整机重算尚未验证。闭环通过前，A1 保持待验收。
2. **A2 拆批可用，性能未过。** 在所测混批 trace 中原生直读覆盖 50%、迁移 0 字节、每步 16 次 FIA。按请求拆批无需 LSE。同精度异布局的 A2 验证保留了原生历史，不能代替 A1 关闭拆批时的逐层迁移断言。补该用例，勿重跑全部边界矩阵。
3. **固定校准已实现。** 冻结参数绑定模型快照，缺参数首写前回退，存量页不换 scale。留出集最大通道饱和率 3.91% 低于 5%，不能据此推断任务质量。反向首批仅补一次确定性检查，长工具任务按独立任务 ID 对照全 BF16，分开记录完成与成功。

**合入条件。** 保留 4B 的两类 8/8 回归，按实际布局验证各层 KV 与输出。A1 合入取决于恢复和数值正确性。A2 默认关闭，性能筛选失败不阻塞 A1、D1 和多卡 BF16 图。

**暂缓的优化。** #42 已完成预热、索引与 launcher 缓存、纯 INT8 批内 prefill/decode 分派。停止旧 1/2/4/8 组扫描。只有新版长上下文整模画像确认 FIA 限速时，才实现两组各 8 请求切片直写，避免 `torch.cat`。[第六轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587) 的 1654.8→1168.7 µs 仅为单层证据。

### 集成 A 与 P1，优先实现原生 INT8 图回放

**集成风险。** 以共同祖先 `339544b` 对 `27a50dd` 与 #46 两个版本逐文件执行 `git merge-file`。4 个共同修改文件中，配置和调度文件可文本合并。与 `5af3d99` 合并时 attention、V2 runner 各有 1 处冲突，换成 `5e5545e` 则分别有 4、1 处。先引入 A1 生命周期和固定校准，保留布局登记、目标层数与选图字段。量化图必须在校验真实回放成功后才提交布局。子批融合与旧宽分组的冲突另行处理。仅做文本预演。

| 次序 | 可独立提交的改动 | 进入下一步的条件 |
| --- | --- | --- |
| 1. 共存 | 以 `27a50dd` 为基础，待 A1 故障恢复通过后引入 `5af3d99` 及必要修复，保留固定校准，先关拆批。保留 P1 的选图和 A 的预热、页与计数，显式关闭旧宽分组、融合写入和 QDQ。先保持 BF16 走图、INT8 走原生 eager | 分别回归两边单测与 A1 两类 8/8。BF16→INT8→BF16 连续换批不串页，不丢 GDN 状态 |
| 2. 捕获和分派 | 建议新增默认关闭的 `native_int8_graph`，依赖 `graph_decode` 和 `native_int8_decode`。先支持固定页纯原生 INT8 单 token decode，从低并发和可容纳的常用满批开始。为相同形状的两种布局独立捕获、独立索引，禁止复用 BF16 图 | 校准版本、物理布局和页地址有效，无迁移，才允许命中。其余 INT8 形状走兼容的 A1 eager。关闭新开关仍保留 P1 |
| 3. 动态更新 | 捕获前固定 K/V 页、逐层 scale、写槽、输出和 workspace 地址。写入与 BNSD FIA 一起捕获。逐步更新有效行、页表、slot、真实长度和 GDN 索引 | 跨 128/640 边界、页号乱序、长短请求替换和连续增长均与同 scale 的 INT8 eager 对齐。若直接写入无法捕获，先保留 eager，记录首个不支持的算子 |
| 4. 扩展覆盖 | 首批形状通过后按实际未命中 token 数选择小批形状，优先覆盖 Agent 常用的低并发。再评估缓冲复用与减少主机同步，每次只动一项 | 统计有效 decode token 图命中率、端到端耗时、捕获成本和额外显存。若填充行可能覆盖真实页，禁用该形状 |

**实现入口与风险**

- [V2 选图](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/model_runner.py#L1099-L1160)当前拒绝非 BF16。分派前须同时核对请求精度和实际驻留布局，捕获时显式构造原生 INT8 的写入与读取，不能沿用 BF16 合成预热批。复用 [ACL Graph 管理器](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/aclgraph_utils.py#L127-L170)，按格式区分同形状图与资源。地址或校准版本变化则失效重捕获。
- [A 的运行计划](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/mixed_kv.py#L953-L996)按当步最大长度裁剪页表，[直读算子](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/paged_c8.py#L116-L151)传入 Python 长度列表。改为固定容量页表缓冲，按实际长度更新有效区。参考 [FIA 任务注册](https://github.com/wei0py/vllm-ascend/blob/062ec4a09e3d6b2bbf901af335e5060da255dc97/vllm_ascend/attention/attention_v1.py#L780-L845)接入可更新参数，验证 BNSD 和反量化参数能在回放中生效，防止沿用捕获时长度或上一批的页号。
- [量化执行校验](https://github.com/wei0py/vllm-ascend/blob/27a50ddb20720cb141f81aa424fd1db93e410675/vllm_ascend/worker/v2/model_runner.py#L919-L942)在回放统计前检查 `attention_layers`，现有回放分支会按 BF16 补记层数和 FIA 次数。仅放宽选图条件可能提前报错或误记格式。保留 eager 校验，图路径按成功回放的图标识和捕获任务清单校验格式、层和写入。区分推算计数与实际设备证据。负例强制错配格式或缺少写入任务，必须在执行前拒绝。独立 profile 加页内容抽查验证 INT8 写入、各卡所有目标层的 BNSD FIA 和无历史 gather。

### C 只修阻塞，B 暂停速度搜索

[最新回传](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8183304796) 中 C 的 INT8 c1/129 已通过，write-on 仍有 2/1024 个 V 码值不符，比例 0.1953% 超过 0.1%。不再排查历史位比较。记录差异元素的输入、scale 和舍入前值，统一参考实现与 Triton 的运算顺序。先过三档 write-on、缓存字节、恢复 K/V 和 FIA 输出，再按完整 decode step 搜索量化、打包和 scatter。未过时保持关闭，禁止放宽门槛。

B（INT4）保留容量候选与长上下文质量复核。CPU 描述符补丁保留，顺序两轮的 2.73% 差值不足以证明收益。两者都不占用首轮独立搜索树。

## D 借鉴 Allotrope，在同一请求内混用 KV 精度

本计划的 D 结合[探索指南](../rsi-exploration-guide.md)中的 D（算子分派）、E（压缩页容量）和封页量化建议。借鉴 [Allotrope 的共享存储](https://arxiv.org/html/2612.14202v1#S5.SS2)与[异构 attention](https://arxiv.org/html/2612.14202v1#S5.SS3)。H100 的算子切换点、容量倍数和加速比不作为 910B 的配置或验收值。

**首个策略将已封口的历史块转为 INT8，未封口的尾块保留 BF16。** [已有实测](2026-12-26_mixkv-v0.35_910B实测.md#L151-L185)验证了不同请求同一步混批、`auto` 在线降档和 packed 混批功能。现有[调度器](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/core/mixed_kv_scheduler.py#L83-L137)按请求选择格式。一次请求内的不同历史块共享同一个 query 的 softmax 分母，这部分仍待实现。

### D1 复用共享页池，先验证真实压缩

**先消除两套全量页。** 在 A1 的安全路径上独立开关 D1，先按需映射 INT8 ND 物理页，避免按全部 BF16 页预分配。再将原生请求的 BF16 prefill 页改作临时页，chunked prefill 保留仍需读取的历史，最后一段完成且设备读写结束后才归还。预留回退转换所需空间，无法保证时在首写前选择旧布局。仅懒分配 sidecar 而不减少 BF16 常驻预留，不算完成。

- 复用 [`MixedKVArena`](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/core/mixed_kv_arena.py#L80-L137) 的分配、回收和[逻辑页地址更新](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/mixed_kv.py#L161-L180)。沿用逻辑块 ID，增加每块的格式、物理单元、有效长度和 scale 引用。首版只覆盖一个普通 attention 层组，GDN 独立存放。区分 640-token 管理块和 128-token 算子页，按管理块封口，避免提前回收仍被同块其他子页引用的单元。
- 映射与回收测试可先在 CPU 并行。接入直读前，先在**全 INT8** 请求上核对与 A 相同的布局和 scale 契约。现有 packed 字节平面不能直接假定是 FIA 的连续 ND 页。若不兼容，按格式分配满足对齐要求的物理页或使用能直读该布局的算子。每步还原整段 BF16 历史的路径不能晋级。
- 固定总显存和延迟上限，用长短交错及突发流对照固定页与共享页池。分别计入 payload、scale、对齐、地址表、GDN 和临时空间。记录可驻留 token、持续达标到达率、抢占和重算。此前容量断言未触及 BF16 上限，先证实负载达到容量压力，再判断收益。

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

**每个 TP 分开验收，同一集成提交、相同卡组、等总显存、同请求轨迹。** 固定模型快照和权重格式，采用同步调度、无前缀缓存，保留 #43 的 `FULL_DECODE_ONLY`。先把四种配置跑通，正确性与计时分离。下表均为计划。

| 配置 | 主要比较 | 要回答的问题 |
| --- | --- | --- |
| 原生全 BF16 图，关闭 MixKV | 与 P1 比 | 集成后框架还有多少额外开销 |
| P1 纯 BF16 图 | 与原生 INT8 图比 | 同模式下改变 KV 精度是否有效 |
| A1 纯 INT8，关闭 INT8 图，走原生 eager | 与原生 INT8 图比 | 只切换 INT8 图有多少收益 |
| 原生 INT8 图 | 与原生全 BF16 图比 | 服务对最终基线有无优势 |

1. **先确认执行路径。** 单层验证长度更新和量化写入，再上整模。冻结相同输入、scale 和采样，逐层核对写入页、当前 token、跨页边界及贪心输出。单独报告符合条件的 decode 步命中率和全部 decode token 覆盖率，包括末批回退。遇到错图、错页或只看见推算计数，停止性能搜索。
2. **判定是否追平。** 同卡同预热，关闭 trace 和 profiler。先筛选，再对入围的 INT8 图与 P1 做至少 6 个预先约定的独立交叉块，交替 ABBA 和反序。每块按两组吞吐几何均值之比取对数，算单侧 95% t 下界再取指数。每轮 63 个请求不作独立重复。下界 ≥0.95 判为追平，>1 才宣称稳定领先该对照，TTFT/TPOT P95 配对汇总退化均须 ≤5%，另列最差轮。以 #43 均值换算，约 510 tok/s 仅作 4B 单卡 c16 排查参考，验收分母必须来自同轮。若只追平，转向容量与混批。若未追平，按 profile 中的图外同步、参数刷新、写入或 FIA 耗时选最大项，每次只改一项。
3. **混批与容量分开。** A2 先与 A1 比较同一到达序列，再与全 BF16 图比较端到端耗时。若主要损失来自整批退图，另做限制等待时间的同精度组批，保留公平性与超时回退，计入排队及 TTFT。不能只看满批吞吐。D1 以约 16k 实际输入尝试 c16，报告可驻留 token、抢占和峰值。满载失败则报告容量边界并按共同可行并发测速度。计入图工作区和捕获占用，禁止靠减少 BF16 对照预算制造收益。
4. **先做任务基线。** 现在即可用全 BF16 图建立本栈 Agent 对照，记录每题模型、工具、重试耗时与 decode 并发分布。若任务很少达到 c16，优先实现常见的小批图。质量达标后再对照固定 INT8 和动态选档。短请求未受益时默认保留 BF16，仅在能改善任务耗时或满足容量约束的场景启用低精度。

## Co-RSI 怎么选下一版

沿用[首轮工作区流程](2026-12-28_modelarts-mixkv-rsi-round1.md)和[探索指南](../rsi-exploration-guide.md)。首轮自动化未跑通，先确认实际导入路径与候选 SHA，运行 `corsi doctor`、`corsi plan`、`corsi evaluate`。基线可复现后再用 `corsi run` 和 `corsi report`。评测脚本、门槛、采样参数、模型快照、校准集和留出集在搜索工作树外冻结。

- **评估。** 每条树每轮扩展 2–3 个可独立回退的子提交。按父版→候选→候选→父版同卡交叉计时，同轮另跑全 BF16。计时关闭 trace 和 profiler，独立取证。用 [`mixed-3way`](../../dataset/mixkv-perf/README.md) 显式指定 c16 固定精度对照，A 加测真实 16k 输入，c4 突发流检查短请求回归。固定各档请求数和生成长度，分开报吞吐、TTFT/TPOT P95、峰值显存、错误与回退。
- **先验正确性。** 崩溃、OOM、错页、未命中目标路径、质量或尾延迟超限均不得晋级。设备中断、日志缺失标记为缺证。对同一父版做重复计时估计波动，候选提升超过该波动且独立复验同向才保留。连续两轮无改善或卡时用尽时停止，保留最后通过者。
- **分树评分。** 令 p 为父版、c 为候选。A 的纯 INT8 与混批分别按整模吞吐 Q 计算 `(Qc−Qp)/(Qc+Qp)`。原生 INT8 图先过上述门槛，再按 TPOT 评分。C 使用完整 step 耗时，均按 `(Tp−Tc)/(Tp+Tc)` 计分。D1 按等显存、同延迟上限下的持续达标到达率使用吞吐公式。D2 先过数值门槛，D3 按整步耗时、D4 按质量受约束的平均任务耗时使用时间公式。仅在同负载、同阶段内排序。峰值吞吐、单层微秒和等显存容量分别报告，不跨树合分。

## 组合与最终验收

复用上面的四组对照，A2 与 D1 分别开关，核对图命中、混批回退和重算，禁止将单项加速相乘。D 单独对照全 BF16、A 纯 INT8、固定窗口和语义策略，分别统计容量与等并发耗时。D1 首版先验 eager 容量，再接入 INT8 图，分别报告失去图回放的成本和集成后的容量。D 关闭后新请求走原路径，存量请求沿用兼容读路径直至结束。C 只在兼容的固定页路径单独开关复验。若某条线未胜出，组合排除该项。原始 vLLM 仅按[性能对照](../性能对照.md)作历史参照。

最终在同一模型、显存预算和任务流上，对照优化后的全 BF16、固定低精度和 Harness 按难度选档。通过 `kv_cache_precision` 传递精度，用 trace 核对实际执行。按任务 ID 配对统计完成数、成功数、成功转失败和平均端到端耗时，计入全部模型请求、工具、重试与失败。沿用指南，**建议将平均耗时降低至少 10%**，成功率差（候选减 BF16）的单侧 95% 置信下界不低于 −2 个百分点。现有 [28 题](../../dataset/harness/README.md) 只作回归，最终使用独立留出集。若证据不足，保持 BF16 默认值。

每轮回传父子 SHA、实际构建、开关、数据版本、复跑命令、逐轮数字、失败原因、卡时及回退方式。新增实测同步更新[性能对照](../性能对照.md)与[项目进度](../进度.md)。

## #46 只给新版本一次限量筛选

[报告](2026-12-30_mixkv-pr41-a1-a2-910B.md) · [原始摘要](raw/2026-12-30_pr41-a1-a2-mixed50-cross-blocks.json) · [融合子批实现](https://github.com/wei0py/vllm-ascend/blob/5e5545e09ae151077c2bc8bfaf4e54747304368a/vllm_ascend/attention/mixed_kv.py#L2091-L2165)

**停止旧版计时。** `5af3d99` 的 `mixed-50` c16 共 12 次运行，6 个相邻配对组成 3 个完整交叉块。按原始吞吐复算，A2 与 BF16 的几何均值为 178.40 与 209.96 tok/s。比值为 0.8497，按 6 对得下界 0.8379，按 3 个完整块得约 0.8372。六对中吞吐比最高仅 0.8601。剔除首对仅作敏感性分析，吞吐比仍为 0.8540，TTFT/TPOT P95 分别高 25.0%/18.1%。A1 只有两次约 96–97 tok/s，保留为正确性回退。纯 INT8 的 202.99 tok/s 来自另一负载，无同轮对照。

**继续的顺序与停止条件**

1. **先修验证脚本。** `5e5545e` 的[离线 probe](https://github.com/wei0py/vllm-ascend/blob/5e5545e09ae151077c2bc8bfaf4e54747304368a/tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py#L48-L64)开启 split 却未开 native，[配置校验](https://github.com/wei0py/vllm-ascend/blob/5e5545e09ae151077c2bc8bfaf4e54747304368a/vllm_ascend/ascend_config.py#L684-L699)会拒绝。另一个问题是[验证器](https://github.com/wei0py/vllm-ascend/blob/5e5545e09ae151077c2bc8bfaf4e54747304368a/tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py#L227-L262)在 split 时跳过融合计数，末尾又要求非空。CPU 模拟确认，即使提供 8 层融合且逐层校验的 trace 也会失败。离线透传 native 和固定校准，split 强制启用优化校验，测试一条 BF16 加一条 INT8 时要求 16 次 FIA、8 个 native decode 层、8 个已验证融合层、无原生历史展开或迁移。另用缺一层的反例证明能拦截。仅通过 split smoke 不能证明融合命中。
2. **单卡正确性收尾。** A1 关闭拆批，向中间层迁移注入一次失败。验证受影响的整批历史作废、重排、重算后 token 对齐，无重复输出或循环抢占。另验同精度异布局的 A1 迁移。A2 新版仅回归受改动的子批，覆盖非连续行和请求重排。关闭融合写入，验证和计时分开，记录实际补丁与 SHA。
3. **只筛新版。** 先同卡等量预热，关闭 trace、校验和 profiler，对 `5e5545e` A2 与同配置全 BF16 跑一组 ABBA 和一组 BAAB，共 8 次。固定 `mixed-50` c16，每轮 64 条、每条输出 128 token。固定校准文件，记录两端实际开关。每块按臂取几何均值，计算 A2/BF16。每块需同时满足吞吐比 ≥0.95 和 TTFT/TPOT P95 比均 ≤1.05。若两块都未通过，停止这一版。若一好一差，先查运行漂移与路径。两块都达标才另开预先固定的独立验收，筛选样本不并入下界。按旧结果仅追平 95% 的点估计也需提速约 11.8%。
4. **把卡时留给能改变结论的改动。** 对同一混批取一次独立设备时间线，分开量化子批索引、页表拷贝、gather、两次 FIA 和写回。优先把逐层重复构造的行索引、页表与 slot 按同一步同一元数据缓存，层间只更新 Q/K/V。若双 FIA 为主，试带等待上限的同精度组批，计入排队与 TTFT。避免用主机 `forward_seconds` 推断 NPU 占比。纯 INT8 只做快速不退化检查，正式交叉复验留给锁定的集成版本。暂缓扩大并发扫描、A1 全量计时和重复同一任务集。

## #45 与 #46 合入后的任务与依赖

已保留 #45 的并发扫描和 [#46 的完整报告](2026-12-30_mixkv-pr41-a1-a2-910B.md)。以下任务按依赖启动，每项独立记录提交、配置、结果与回退方式。新结果另开 PR，保留原始单卡数据。

| 优先级 | 任务与起点 | 完成条件 | 依赖 |
| --- | --- | --- | --- |
| P0 | 4B TP2 原生 BF16 图 → 受限 P1 | 先关闭 MixKV 建基线，再仅为验证过的 TP2 组合开放 P1。两卡的图选择、回退、填充和通信顺序一致，换批与跨页输出对齐。记录 HCCL、每卡峰值、最慢 rank 时间和有效 token 覆盖率 | 现在可做，不等 A2 |
| P0 | A1 异常恢复与固定校准 | 在 `5af3d99` 关闭拆批，验证同精度异布局、一次中间层故障后的整批重算。冻结校准并补独立长工具任务对照 | 单卡可做。恢复通过后才集成 A1 |
| P0 | D1 页回收与 27B 预算 | 先做地址与回收单测。同时核对模型快照、权重格式、可用卡数和拓扑。实机验证释放的 BF16 页可供新请求使用，按最紧张的 rank 判容量 | 可先设计。复用 A1 的路径须过恢复验证。FP8 兼容另验 |
| P1 | A2 旧布局子批融合 | 仅在修好 smoke 并验证实际融合后，对 `5e5545e` 加修复做上节两块筛选。未过则保持默认关闭，停止这一版计时 | 单卡独立，不阻塞 P1、D1 或纯 INT8 图 |
| P1 | 多卡原生 INT8 图 | 先过同 TP、同 scale 的 INT8 eager 数值回归，再捕获并按四组对照验收。D1 开关单独计量 | TP2 P1 和 A1 恢复通过，分片校准可用。容量不足时先解决 D1 |
| P1 | 27B TP4 与 Agent | 全 BF16 图任务基线可先做。按真实并发选图，按任务 ID 核对成功率、工具与重试耗时。低精度对照另记固定精度和动态选档 | 先验证原生部署可行性，低精度对照依赖相应后端路径 |

**#45 使用约定。** [并发扫描脚本](../../dataset/mixkv-perf/run_batch_sweep.py)默认已包含 c24/c32。日常扫描显式传 `--batch-sizes 1,2,4,8,16`，只测 c16 时传 `--batch-sizes 16`。高并发容量专项另传 `--batch-sizes 24,32`，服务设 `--max-num-seqs 32` 或更高，先确认显存足够。P1 当前按实际 decode 批次判断，超过 16 条会回退 eager。按 trace 区分满批、末批和排队，不把客户端并发当成图命中证据。
