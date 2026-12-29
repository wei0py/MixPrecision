# MixKV RSI 执行计划：INT8 直读、BF16 图回放与请求内异构 KV

2026-12-29 · [项目进度](../进度.md) · [性能对照](../性能对照.md) · [#35 的 910B 记录](2026-12-29_mixkv-rsi-pr32-910B.md)

**单卡优先 A（P2），多卡并行 A 和 P1。** A 消除历史 KV 展开，P1 减少逐算子提交的等待。新增 D，先验证共享页池能否支持直读，再让同一请求的历史块和近期窗口使用不同精度。C 只修写入正确性。各方向先交付最小可用版本，再交给 Co-RSI 搜索。本次仅更新计划，未启动搜索。

## 起点与分工

固定 Qwen3.5-4B 同一快照、单卡 910B4、CANN 9.3.0.P253、`TP=PP=DP=1`，权重与激活保持 BF16。沿用 [#35 的版本约定](2026-12-29_mixkv-rsi-pr32-candidates.md)。按提交检出，每条线使用独立工作树，不能把其他候选的未提交改动带入计时。

| 用途 | 仓库与分支 | 固定提交 | 首项交付 |
| --- | --- | --- | --- |
| 共用 vLLM | `wei0py/vllm` · `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | 保持请求协议与页表接口不变 |
| Ascend 共同祖先 | `wei0py/vllm-ascend` · `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | 用于追踪差异，默认关闭融合写入 |
| A（P2） | vLLM-Ascend · `cursor/int8-nd-native-paged-attn-1e01` | [`cdeffbd`](https://github.com/wei0py/vllm-ascend/commit/cdeffbd2bd9b0b74020773471ebcee436eff490a) | 纯 INT8 单组直读整模 |
| P1 | vLLM-Ascend · `mixkv/v0.35.0rc1-int8-c16` | [`624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db) | 复用已有 BF16 画像的版本，接通纯 BF16 c16 图回放 |
| D 请求内异构 KV | vLLM-Ascend · 从 A 分支独立检出 | [`cdeffbd`](https://github.com/wei0py/vllm-ascend/commit/cdeffbd2bd9b0b74020773471ebcee436eff490a) | D1 先验证共享页池，接入 A 时另记通过验证的父提交 |
| C 后备 | vLLM-Ascend · `cursor/fused-kv-write-probe-a05a` | [`6950d3c`](https://github.com/wei0py/vllm-ascend/commit/6950d3cbab552d6e42df5f93cadce4c60a710d31) | 先对齐 INT8 V 量化舍入 |

建议按总卡时分配 **A 40%、P1 30%、D 25%、C 5%**。三张卡时，前两张分别推进 A 和 P1，第三张轮转 D、C 和独立复验。复验计入所属方向。D 等待前置实现或 C 无新修复时，空余卡时转给 A/P1。每组对照在同一卡完成。

## 第一批代码改动

### A（P2）先消除历史展开

[纯 INT8 c16 的画像](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174593555) 中，`_gather_mixed_kv` 占设备算子时间 85.97%。该比例来自固定页宽分组版本，实际能节省多少要看整步计时。

1. **先打通读写。** 在 [`forward_mixed_kv`](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/mixed_kv.py) 的 gather 前加默认关闭的纯 INT8 分派。按模型版本加载独立校准的逐层 K/V 通道 scale，使 prefill 和 decode 共用真实 INT8 ND 页。既有逐 token/head 动态 scale 页不能直接交给静态接口。缺参数时在首写前回退，已写入的请求保持格式直到结束。
2. **只写新增 token。** 复用 [分页算子](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/paged_c8.py) 和 [融合量化写入](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/ops/triton/c8_nd_write.py)。沿用 640 逻辑块到 5 个 128-token 页的映射。先验跨页读写、GDN 状态、实际页和 scale 字节、稠密参考输出及生成质量，再核对纯 decode 每步无历史 gather、8 层共 8 次 FIA。
3. **可运行后分支搜索。** 分别尝试复用 FIA workspace、复用页表与长度缓冲、减少增量写入访存。每次仅改一项。若长上下文整模仍受 FIA 限制，再做两组各 8 请求的切片直写，共 16 次 FIA，避免 `torch.cat`。[第六轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587) 的 c16/16384 单层 1654.8→1168.7 µs 只支持这个候选。沿请求维度拆批无需 LSE，停止旧的 1/2/4/8 组扫描。请求内的 LSE 合并只在 D2 验证。

**阶段目标**为同轮、同执行模式下纯 INT8 c16 整模吞吐达到 BF16 的 95%，随后争取超过 100%。另列相对 P1 优化后 BF16 的差距。分页 QDQ 仍驻留 BF16，不能作为真实压缩候选。

### P1 先让固定页纯 BF16 decode 命中图

[第三轮 BF16 画像](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8177307384) 中设备空闲约 75%，FIA 只占整步 0.54%。空闲原因需由回放与时间线确认。

1. 在 [`configure_mixed_kv`](https://github.com/wei0py/vllm-ascend/blob/624d2b755bcf52bc270dc440a314c7728f6081db/vllm_ascend/core/mixed_kv_scheduler.py#L140-L183) 增加默认关闭的受限选项。仅放宽受支持配置的 eager 检查，保留同步调度等约束。[V2 runner](https://github.com/wei0py/vllm-ascend/blob/624d2b755bcf52bc270dc440a314c7728f6081db/vllm_ascend/worker/v2/model_runner.py) 在选图前判定资格。首版只允许固定页、纯 BF16、c16、单 token decode。预填充、混合格式、转换、packed 及形状不符走 eager。
2. 复用 ACL Graph 和固定地址输入，每步刷新有效行、长度、slot、页表和 GDN 索引。请求替换与跨页时验证结果和状态隔离，记录回放次数与回退原因。未命中回放先修分派。
3. 命中后按空闲时间线分别搜索元数据批量更新、消除主机同步、合并重复小算子。**阶段目标**为同卡纯 BF16 c16 的 TPOT ≤40 ms、输出 ≥380 tok/s，独立 profile 的 Computing ≥55%。图收益单列，避免归给精度变化。

### C 只修阻塞，B 暂停速度搜索

[最新回传](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8183304796) 中 C 的 INT8 c1/129 已通过，write-on 仍有 2/1024 个 V 码值不符，比例 0.1953% 超过 0.1%。不再排查历史位比较。记录差异元素的输入、scale 和舍入前值，统一参考实现与 Triton 的运算顺序。先过三档 write-on、缓存字节、恢复 K/V 和 FIA 输出，再按完整 decode step 搜索量化、打包和 scatter。未过时保持关闭，禁止放宽门槛。

B（INT4）保留容量候选与长上下文质量复核。CPU 描述符补丁保留，顺序两轮的 2.73% 差值不足以证明收益。两者都不占用首轮独立搜索树。

## D 借鉴 Allotrope，在同一请求内混用 KV 精度

本计划的 D 结合[探索指南](../rsi-exploration-guide.md)中的 D（算子分派）、E（压缩页容量）和封页量化建议。借鉴 [Allotrope 的共享存储](https://arxiv.org/html/2612.14202v1#S5.SS2)与[异构 attention](https://arxiv.org/html/2612.14202v1#S5.SS3)。H100 的算子切换点、容量倍数和加速比不作为 910B 的配置或验收值。

**首个策略将已封口的历史块转为 INT8，未封口的尾块保留 BF16。** [已有实测](2026-12-26_mixkv-v0.35_910B实测.md#L151-L185)验证了不同请求同一步混批、`auto` 在线降档和 packed 混批功能。现有[调度器](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/core/mixed_kv_scheduler.py#L83-L137)按请求选择格式。一次请求内的不同历史块共享同一个 query 的 softmax 分母，这部分仍待实现。

### D1 复用共享页池，先验证真实压缩

- 复用 [`MixedKVArena`](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/core/mixed_kv_arena.py#L80-L137) 的分配、回收和[逻辑页地址更新](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/mixed_kv.py#L161-L180)。沿用逻辑块 ID，增加每块的格式、物理单元、有效长度和 scale 引用。首版只覆盖一个普通 attention 层组，GDN 独立存放。区分 640-token 管理块和 128-token 算子页，按管理块封口，避免提前回收仍被同块其他子页引用的单元。
- 可与 A 并行做地址映射与回收测试，A 的布局验证通过后再接入直读。接入直读前，先在**全 INT8** 请求上核对与 A 相同的布局和 scale 契约。现有 packed 字节平面不能直接假定是 FIA 的连续 ND 页。若不兼容，按格式分配满足对齐要求的物理页或使用能直读该布局的算子。每步还原整段 BF16 历史的路径不能晋级。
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

## Co-RSI 怎么选下一版

沿用[首轮工作区流程](2026-12-28_modelarts-mixkv-rsi-round1.md)和[探索指南](../rsi-exploration-guide.md)。原首轮自动化未跑通，先确认实际导入路径与候选 SHA，运行 `corsi doctor`、`corsi plan`、`corsi evaluate`。基线可复现后再用 `corsi run` 和 `corsi report`。评测脚本、门槛、采样参数、模型快照、校准集和留出集在搜索工作树外冻结。

- **评估。** 每条树每轮扩展 2–3 个可独立回退的子提交。按父版→候选→候选→父版同卡交叉计时，同轮另跑全 BF16。计时关闭 trace 和 profiler，独立取证。用 [`mixed-3way`](../../dataset/mixkv-perf/README.md) c16 固定精度对照，A 加测真实 16k 输入，c4 突发流检查短请求回归。固定各档请求数和生成长度，分开报吞吐、TTFT/TPOT P95、峰值显存、错误与回退。
- **先验正确性。** 崩溃、OOM、错页、未命中目标路径、质量或尾延迟超限均不得晋级。设备中断、日志缺失标记为缺证。对同一父版做重复计时估计波动，候选提升超过该波动且独立复验同向才保留。连续两轮无改善或卡时用尽时停止，保留最后通过者。
- **分树评分。** 令 p 为父版、c 为候选。A 按整模吞吐 Q 计算 `(Qc−Qp)/(Qc+Qp)`。P1 使用 TPOT，C 使用完整 step 耗时，均按 `(Tp−Tc)/(Tp+Tc)` 计分。D1 按等显存、同延迟上限下的持续达标到达率使用吞吐公式。D2 先过数值门槛，D3 按整步耗时、D4 按质量受约束的平均任务耗时使用时间公式。仅在同负载、同阶段内排序。峰值吞吐、单层微秒和等显存容量分别报告，不跨树合分。

## 组合与最终验收

将胜出改动移植到同一集成提交，用独立开关重测全关、仅 A、仅 P1、A+P1。P1 初版仅服务纯 BF16 批次，A 仅服务纯 INT8 批次，两项可能在不同 step 命中。记录各自覆盖率和混批回退率，不能把单项加速相乘。D 单独对照全 BF16、A 纯 INT8、固定窗口和语义策略，分别统计容量与等并发耗时。D 首版走 eager，单独报告失去 P1 图回放的成本。D 关闭后新请求走原路径，存量请求沿用兼容读路径直至结束。C 只在兼容的固定页路径单独开关复验。若某条线未胜出，组合排除该项。原始 vLLM 仅按[性能对照](../性能对照.md)作历史参照。

最终在同一模型、显存预算和任务流上，对照优化后的全 BF16、固定低精度和 Harness 按难度选档。通过 `kv_cache_precision` 传递精度，用 trace 核对实际执行。按任务 ID 配对统计完成数、成功数、成功转失败和平均端到端耗时，计入全部模型请求、工具、重试与失败。沿用指南，**建议将平均耗时降低至少 10%**，成功率差（候选减 BF16）的单侧 95% 置信下界不低于 −2 个百分点。现有 [28 题](../../dataset/harness/README.md) 只作回归，最终使用独立留出集。若证据不足，保持 BF16 默认值。

每轮回传父子 SHA、实际构建、开关、数据版本、复跑命令、逐轮数字、失败原因、卡时及回退方式。新增实测同步更新[性能对照](../性能对照.md)与[项目进度](../进度.md)。
