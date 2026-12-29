# MixKV RSI 执行计划：INT8 原生直读与 BF16 图回放

2026-12-29 · [项目进度](../进度.md) · [性能对照](../性能对照.md) · [#35 的 910B 记录](2026-12-29_mixkv-rsi-pr32-910B.md)

**只有一张卡时优先做 A（P2）。资源允许时，A 与 P1 独立迭代，C 先修正确性。** A 消除将历史 INT8 KV 展开成 BF16 的开销，P1 减少 BF16 decode 逐算子提交的等待。两条路径都还缺可运行的整模实现。各自先提交最小可用版本，再交给 Co-RSI 搜索。本文只安排开发与评测，未启动搜索。

## 起点与分工

固定 Qwen3.5-4B 同一快照、单卡 910B4、CANN 9.3.0.P253、`TP=PP=DP=1`，权重与激活保持 BF16。沿用 [#35 的版本约定](2026-12-29_mixkv-rsi-pr32-candidates.md)。按提交检出，每条线使用独立工作树，不能把其他候选的未提交改动带入计时。

| 用途 | 仓库与分支 | 固定提交 | 首项交付 |
| --- | --- | --- | --- |
| 共用 vLLM | `wei0py/vllm` · `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | 保持请求协议与页表接口不变 |
| Ascend 共同祖先 | `wei0py/vllm-ascend` · `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | 用于追踪差异，默认关闭融合写入 |
| A（P2） | vLLM-Ascend · `cursor/int8-nd-native-paged-attn-1e01` | [`cdeffbd`](https://github.com/wei0py/vllm-ascend/commit/cdeffbd2bd9b0b74020773471ebcee436eff490a) | 纯 INT8 单组直读整模 |
| P1 | vLLM-Ascend · `mixkv/v0.35.0rc1-int8-c16` | [`624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db) | 复用已有 BF16 画像的版本，接通纯 BF16 c16 图回放 |
| C 后备 | vLLM-Ascend · `cursor/fused-kv-write-probe-a05a` | [`6950d3c`](https://github.com/wei0py/vllm-ascend/commit/6950d3cbab552d6e42df5f93cadce4c60a710d31) | 先对齐 INT8 V 量化舍入 |

三张卡时，建议首轮总卡时 **A 45%、P1 40%、C 修复与独立复验 15%**。前两张分别跑 A 和 P1，第三张用于正确性、候选换序复验与组合。C 未过关时将其性能搜索预算转给复验。不同卡的绝对耗时不直接比较。

## 第一批代码改动

### A（P2）先消除历史展开

[纯 INT8 c16 的画像](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174593555) 中，`_gather_mixed_kv` 占设备算子时间 85.97%。该比例来自固定页宽分组版本，实际能节省多少要看整步计时。

1. **先打通读写。** 在 [`forward_mixed_kv`](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/mixed_kv.py) 的 gather 前加默认关闭的纯 INT8 分派。按模型版本加载独立校准的逐层 K/V 通道 scale，使 prefill 和 decode 共用真实 INT8 ND 页。既有逐 token/head 动态 scale 页不能直接交给静态接口。缺参数时在首写前回退，已写入的请求保持格式直到结束。
2. **只写新增 token。** 复用 [分页算子](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/attention/paged_c8.py) 和 [融合量化写入](https://github.com/wei0py/vllm-ascend/blob/cdeffbd2bd9b0b74020773471ebcee436eff490a/vllm_ascend/ops/triton/c8_nd_write.py)。沿用 640 逻辑块到 5 个 128-token 页的映射。先验跨页读写、GDN 状态、实际页和 scale 字节、稠密参考输出及生成质量，再核对纯 decode 每步无历史 gather、8 层共 8 次 FIA。
3. **可运行后分支搜索。** 分别尝试复用 FIA workspace、复用页表与长度缓冲、减少增量写入访存。每次仅改一项。若长上下文整模仍受 FIA 限制，再做两组各 8 请求的切片直写，共 16 次 FIA，避免 `torch.cat`。[第六轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587) 的 c16/16384 单层 1654.8→1168.7 µs 只支持这个候选。停止旧的 1/2/4/8 组扫描与 LSE 搜索。

**阶段目标**为同轮、同执行模式下纯 INT8 c16 整模吞吐达到 BF16 的 95%，随后争取超过 100%。另列相对 P1 优化后 BF16 的差距。分页 QDQ 仍驻留 BF16，不能作为真实压缩候选。

### P1 先让固定页纯 BF16 decode 命中图

[第三轮 BF16 画像](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8177307384) 中设备空闲约 75%，FIA 只占整步 0.54%。空闲原因需由回放与时间线确认。

1. 在 [`configure_mixed_kv`](https://github.com/wei0py/vllm-ascend/blob/624d2b755bcf52bc270dc440a314c7728f6081db/vllm_ascend/core/mixed_kv_scheduler.py#L140-L183) 增加默认关闭的受限选项。仅放宽受支持配置的 eager 检查，保留同步调度等约束。[V2 runner](https://github.com/wei0py/vllm-ascend/blob/624d2b755bcf52bc270dc440a314c7728f6081db/vllm_ascend/worker/v2/model_runner.py) 在选图前判定资格。首版只允许固定页、纯 BF16、c16、单 token decode。预填充、混合格式、转换、packed 及形状不符走 eager。
2. 复用 ACL Graph 和固定地址输入，每步刷新有效行、长度、slot、页表和 GDN 索引。请求替换与跨页时验证结果和状态隔离，记录回放次数与回退原因。未命中回放先修分派。
3. 命中后按空闲时间线分别搜索元数据批量更新、消除主机同步、合并重复小算子。**阶段目标**为同卡纯 BF16 c16 的 TPOT ≤40 ms、输出 ≥380 tok/s，独立 profile 的 Computing ≥55%。图收益单列，避免归给精度变化。

### C 只修阻塞，B 暂停速度搜索

[最新回传](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8183304796) 中 C 的 INT8 c1/129 已通过，write-on 仍有 2/1024 个 V 码值不符，比例 0.1953% 超过 0.1%。不再排查历史位比较。记录差异元素的输入、scale 和舍入前值，统一参考实现与 Triton 的运算顺序。先过三档 write-on、缓存字节、恢复 K/V 和 FIA 输出，再按完整 decode step 搜索量化、打包和 scatter。未过时保持关闭，禁止放宽门槛。

B（INT4）保留容量候选与长上下文质量复核。CPU 描述符补丁保留，顺序两轮的 2.73% 差值不足以证明收益。两者都不占用首轮独立搜索树。

## Co-RSI 怎么选下一版

沿用[首轮工作区流程](2026-12-28_modelarts-mixkv-rsi-round1.md)和[探索指南](../rsi-exploration-guide.md)。原首轮自动化未跑通，先确认实际导入路径与候选 SHA，运行 `corsi doctor`、`corsi plan`、`corsi evaluate`。基线可复现后再用 `corsi run` 和 `corsi report`。评测脚本、门槛、采样参数、模型快照、校准集和留出集在搜索工作树外冻结。

- **评估。** 每条树每轮扩展 2–3 个可独立回退的子提交。按父版→候选→候选→父版同卡交叉计时，同轮另跑全 BF16。计时关闭 trace 和 profiler，独立取证。用 [`mixed-3way`](../../dataset/mixkv-perf/README.md) c16 固定精度对照，A 加测真实 16k 输入，c4 突发流检查短请求回归。固定各档请求数和生成长度，分开报吞吐、TTFT/TPOT P95、峰值显存、错误与回退。
- **先验正确性。** 崩溃、OOM、错页、未命中目标路径、质量或尾延迟超限均不得晋级。设备中断、日志缺失标记为缺证。对同一父版做重复计时估计波动，候选提升超过该波动且独立复验同向才保留。连续两轮无改善或卡时用尽时停止，保留最后通过者。
- **分树评分。** 令 p 为父版、c 为候选。A 按整模吞吐 Q 计算 `(Qc−Qp)/(Qc+Qp)`。P1 使用 TPOT，C 使用完整 step 耗时，均按 `(Tp−Tc)/(Tp+Tc)` 计分。仅在同负载、同阶段内排序。峰值吞吐、单层微秒和等显存容量分别报告，不跨树合分。

## 组合与最终验收

将胜出改动移植到同一集成提交，用独立开关重测全关、仅 A、仅 P1、A+P1。P1 初版仅服务纯 BF16 批次，A 仅服务纯 INT8 批次，两项可能在不同 step 命中。记录各自覆盖率和混批回退率，不能把单项加速相乘。C 只在兼容的固定页路径单独开关复验。若某条线未胜出，组合排除该项。原始 vLLM 仅按[性能对照](../性能对照.md)作历史参照。

最终在同一模型、显存预算和任务流上，对照优化后的全 BF16、固定低精度和 Harness 按难度选档。通过 `kv_cache_precision` 传递精度，用 trace 核对实际执行。按任务 ID 配对统计完成数、成功数、成功转失败和平均端到端耗时，计入全部模型请求、工具、重试与失败。沿用指南，**建议将平均耗时降低至少 10%**，成功率差（候选减 BF16）的单侧 95% 置信下界不低于 −2 个百分点。现有 [28 题](../../dataset/harness/README.md) 只作回归，最终使用独立留出集。若证据不足，保持 BF16 默认值。

每轮回传父子 SHA、实际构建、开关、数据版本、复跑命令、逐轮数字、失败原因、卡时及回退方式。新增实测同步更新[性能对照](../性能对照.md)与[项目进度](../进度.md)。
