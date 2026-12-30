# MixPrecision RSI 探索指南

## 当前目标

按 [MixKV 方案评测与对比](kv-evaluation.md) 分开评价同并发速度、等显存达标到达率与 Agent 成功率约束下的整题耗时。先在 Qwen3-8B 上建立原生 BF16 对照。单档超过 BF16 是速度收益的证据，容量和 Agent 评测可以独立推进。

## 首轮探索背景

先优化 vLLM + vLLM-Ascend 的 KV 写入、分页 attention 和调度。在同一张 Ascend 910B、同一 Qwen3.5-4B 快照、同一请求流和同一资源预算下，**全 INT8 KV、全 INT4 KV 分别与原生全 BF16 KV 比较**。固定模型权重和激活精度。优先在预先选定的长上下文 decode 负载上，让两档的服务输出吞吐都超过 BF16，并同时通过数值、生成质量和尾时延门槛。随后用固定精度分配验证混批。Harness 动态选档放在引擎过关之后。

现行的 MixKV v0.35 可以按请求设置 `vllm_xargs.kv_cache_precision`。以下以当前 910B 证据为例，也可从其他可复现分支起步。 [项目进度](进度.md) · [代码与实验索引](项目总索引.md)

## 当前实测与瓶颈

| 已有证据 | 怎样用于本轮 |
| --- | --- |
| `e02037f` 同卡 `mixed-3way` c4/c16：BF16 50.82/194.45、INT8 30.32/113.56、INT4 27.16/76.98 tok/s。c16 分别是 BF16 的 58.4% 和 39.6%。 | 保留同口径复跑入口，晋级按相对原生 BF16 的结果判断。 [固定页融合读取实测](资料/2026-12-28_mixkv-verified-fused-gather-910B.md) |
| `339544b` 用一次 Triton 调用合并当前 token 的写入和历史读取，历史 K/V 仍展开为 BF16 TND 交给 FIA。 | 可快速验证量化写入和 launch 节省。当前 910B 结果待验。 [ModelArts 首轮 PR](https://github.com/wei0py/MixPrecision/pull/31) · [融合算子实现说明](https://github.com/wei0py/vllm-ascend/blob/339544b0f1641b114903d344a8d1fe8fe95c9cd5/vllm_ascend/ops/triton/docs/mixed_kv_decode.md) |
| INT8 ND 对 Qwen3.5-4B 的 16Q/4KV/256 维，在 128-token 页、c1/512 上通过读入和数值测试。640-token hybrid 页超过当前 FIA 的 512-token 分页上限。INT8 NZ 仍受 256 维 GQA 限制。 | 沿 ND 探针先测只读，再单独补设备写入和逻辑页映射。历史 128 维 NZ 诊断不作为目标模型验收。 [910B ND / NZ 对照记录](资料/2026-12-28_mixkv-native-paged-int8-910B.md) |
| `paged_qdq` 的 c4/c16 吞吐接近 BF16，驻留页仍为 BF16。 | 作为同量化值正确性对照，低位宽路径的读带宽和容量由实际驻留页验证。 [分页 QDQ 对照](资料/2026-12-28_mixkv-paged-qdq-fused-decode-910B.md) |

## 多分支探索树

从任意可复现的分支开树。根节点登记 MixPrecision、vLLM、vLLM-Ascend 的 SHA、实际加载的构建、CANN、设备、模型、原生 BF16 和起始路径。各子节点只改一个可独立开关的假设，同时对比父节点和同根原生 BF16。优先使用 vLLM-Ascend 的后端、算子和 allocator。页表或调度契约确有缺口时再改 vLLM core。

```mermaid
flowchart TD
    R["任意起始分支：固定原生 BF16 对照和测试"]
    R --> A["A：INT8 ND 原生分页"]
    R --> B["B：INT4 页内解包与融合 attention"]
    R --> C["C：融合新 token 量化与写入"]
    R --> D["D：decode / prefill 分派和混批"]
    R --> E["E：实际压缩页与容量收益"]
    A --> A1["128-token 只读 / 设备写入 / 640-token 页映射"]
    B --> B1["兼容当前码值 / tile 和 scale 布局消融"]
    C --> C1["当前融合开关 / 历史读取保持不变"]
    D --> D1["一次混批调用 / 按格式分组"]
    E --> E1["等并发速度 / 等显存最大达标负载"]
```

### A. INT8 ND 原生分页

- **先做。** 复用 `benchmarks/paged_c8_decode.py` 的 16/4/256 ND 探针，预填相同 block table，按 128-token 页扩到 c1/c4/c16、512/2048/4096 上下文。对比原生 BF16 分页 FIA 和 INT8 ND 分页 FIA。用从 INT8 码值恢复出的 BF16 页检查数值，另用原始 BF16 页比较质量和性能。探针使用静态逐通道 scale；接入前需验证该 scale 的模型级质量，或用 FIA 支持的动态 scale 接通现有逐 token/head 合同。
- **有只读收益后。** 用设备侧 INT8 ND scatter 和融合量化写入分别计时，确保完整 decode step 能覆盖写入开销。再尝试把 640-token 逻辑块映射到五个实际 128-token 子页，核对短尾块、跨页写入、block table、释放及 GDN 分组。若目标形状的原生 FIA 路径仍受限，把 INT8 读入接到 B 的融合算子原型。 [ND 探针源码](https://github.com/wei0py/vllm-ascend/blob/c983223dbd41afa25c1fd24391c47a81c85cbb77/benchmarks/paged_c8_decode.py)

### B. INT4 页内解包与融合 attention

- **先做。** 用单层 Triton-Ascend 或 AscendC 原型直接读取真实 nibble 打包页，沿用当前 INT4 码值和 scale。在同一算子里批量解包、读取 scale、片上恢复一个 tile 后直接计算 QK、softmax 和 PV，避免把整段历史恢复成 BF16 TND 并写回 HBM。先用 c4/2048 和 c16/4096 对比原生 BF16 FIA、现有 INT4 gather+FIA 和新路径；验证正负 nibble、零行、未对齐尾块和 GQA 读入。
- **有融合收益后。** 分别试连续对齐的 payload/scale 布局、scale 预取、多个 query head 复用同一个 KV tile。长上下文可做按页并行，再合并 softmax 统计量。计入解包、流水线和合并时间。沿用现有精度合同和累加参考，数值通过后再做 scale 粒度或存储布局变化。
- **论文依据。** QServe 在 A100 上通过简化解包、预取量化参数和减少控制逻辑优化 KV4 attention，报告比 TensorRT-LLM KV8 内核快约 1.5 倍。UltraQuant 在 2×MI355X 上依靠硬件 FP4 解量化，固定并发吞吐达 BF16 的 1.38 倍，论文的中位 TPOT 测量仍是 BF16 的 1.40 倍。昇腾本轮检验的是片上反量化和访问布局，整模同时报告吞吐与 TPOT。 [QServe §5.3](https://arxiv.org/html/2405.04532#S5.SS3) · [UltraQuant §7](https://arxiv.org/html/2606.20474v3#S7)

### C. 融合新 token 量化与写入

先按 PR #31 在同一构建上对比 `fuse_decode_kv_write=false/true`。保持历史读取和 attention 相同，分别标出 K/V scale 计算、pack/scatter、历史读取、FIA 和 Host 调度耗时。测真实当前 token append，预填页只用于只读子实验。若写入占据关键路径，再将 K/V 量化、打包和 slot 写入合为一次设备调用，并让 attention 使用当前 token 的同一份量化结果。用完整 cache bytes 和数值回归验证边界。 [融合写入开关与复测](https://github.com/wei0py/MixPrecision/pull/31)

### D. decode / prefill 分派和混批

纯 decode 优先走 A/B；对 chunked prefill 保留原生路径，必要时用有界工作区按块恢复历史页。用目标 NPU 实测不同 query token 数的交叉点。单档通过后，固定请求精度比例与到达顺序，比较一次混合调用和按格式分组，记录 reorder、launch、回退及图捕获或 eager 开销。混批收益按实际命中的精度和同一 decode step 的 trace 确认。Allotrope 的方法是为单 token decode 和多 token prefill 选择不同算子，阈值随硬件重测。 [Allotrope §5.3](https://arxiv.org/html/2612.14202v1#S5.SS3)

### E. 实际压缩页与容量收益

复用现有 packed allocator。支持该格式的读写通过后，固定 KV 显存预算及低精度比例，比较真实压缩页和固定预留页。记录有效驻留 token、payload、scale、padding、可分配页、临时工作区、抢占、重算和峰值。用相同到达流测 BF16 容量拐点，再比较达到同一 SLO 的最大请求到达率。容量实验与等并发速度实验分别报告。先测前缀缓存关闭的归因组，再独立测前缀命中和减少 prefill 带来的收益。 [现有 packed 调度器](https://github.com/wei0py/vllm-ascend/blob/339544b0f1641b114903d344a8d1fe8fe95c9cd5/vllm_ascend/core/mixed_kv_scheduler.py) · [Allotrope 容量消融](https://arxiv.org/html/2612.14202v1#S7) · [UltraQuant 高负载分析](https://arxiv.org/html/2606.20474v3#S7)

**第一轮资源分配。** A、B 并行各测一次只读，C 直接复用现有开关。先采集原生 BF16 的性能数据，确认 attention 读取、写入、其他模型算子分别占多少。低位宽读带宽的节省需要覆盖新增解包、scale、写入和调度开销。若同卡完整 step 没有优势，先优化被 profile 证实的耗时项；D/E 依赖真实读写的部分在单档结果明确后展开。

### 每轮选择与回传

用 MCTS 的选择、扩展、评估和回传组织候选。每轮从最有证据的父节点扩展 2–3 个候选，给尚未试过且具备前置条件的主线一次机会。跑完正确性和同档对照再回传；可用 `(T_BF16 − T_候选) / (T_BF16 + T_候选)` 给同一档位的计时试验评分，整模吞吐改用 `R = (吞吐_候选 − 吞吐_BF16) / (吞吐_候选 + 吞吐_BF16)`。INT8 / INT4、只读 / 完整 step / 服务吞吐及容量分别维护统计，组合候选先复测单开。候选触发的崩溃、OOM 或质量退化记失败；缺日志或平台中断补证后重跑。同一候选多次复跑合成一条记录。卡时用尽或连续两轮收益不超噪声时，冻结通过本阶段全部门槛且收益最佳的候选。无候选通过时保留原始结果与下一处瓶颈。 [Co-RSI 工作区示例](https://github.com/openJiuwen-ai/co-rsi/tree/develop/examples/workspace_quickstart)

## 测试方法

1. **正确性。** 用同一量化值的 BF16 分页和小样稠密 FP32 对照检查算子与页表。实际输出相对原始 BF16 的偏差用于量化质量判断。覆盖跨页、长短序列混合、生命周期、非法精度、回退及 GDN。再跑长文检索与无沙箱 Harness/Pi 的逐题质量回归，用同轮 BF16 作为质量参考，排查重复输出或工具参数退化。 [Harness 评测](../dataset/harness/README.md)
2. **单层与完整 step。** 记录只读 attention、量化、写入、完整 step 的设备时间及 wall time。profile 同时记录 Host launch、可获得的 HBM 读写和临时缓冲大小；缺失的硬件计数标明。记录真实页字节、scale 和实际命中精度。同卡换序复跑至少三轮，独立做 trace 与数值校验；性能轮排除预热、首次编译和诊断 trace。
3. **整模服务。** 同一模型、实际 prompt token 数、输出目标、请求序列、卡数、内存预算、上下文和缓存配置。先跑 `run_batch_sweep.py` 的 c4/c16/c24/c32，分别跑 `bf16,int8,int4`；再以 `run_mixed_bench.py --schedule` 和三档 burst fixture 做固定到达流。对关闭 MixKV 的原生 BF16 单独用同一 fixture 测，额外用候选构建的全 BF16 打开 MixKV 测接线开销。两档各自保存输出 tok/s、TTFT/TPOT P50/P95、完成数、错误和回退。服务端 `--max-num-seqs` 须不低于目标并发。 [引擎测试命令](../dataset/mixkv-perf/README.md)


现有 runner 可以用以下命令跑固定并发对照。两个服务使用同一模型别名，基线服务关闭 MixKV，候选服务启用 MixKV 并关闭 trace；两组顺序执行。

```bash
for c in 4 16 24 32; do
  python dataset/mixkv-perf/run_mixed_bench.py \
    --dataset dataset/mixkv-perf/mixed-3way.jsonl \
    --base-url "$BF16_URL" --model "$MODEL" --concurrency "$c" \
    --output "$RESULT_DIR/native-bf16-c$c.json"
done

python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url "$MIXKV_URL" --model "$MODEL" --batch-sizes 4,16,24,32 \
  --modes bf16,int8,int4 --send-precision \
  --output "$RESULT_DIR/mixkv-pure-precision.json"
```

## 首轮引擎验收（历史标准，现行规则见[评测方案](kv-evaluation.md)）

| 放行条件 | 通过标准 |
| --- | --- |
| 真实低精度与质量 | INT8、INT4 分别由 trace 和物理页字节证明。数值、生成回归和目标任务分层通过预先冻结的门槛，候选无法识别的回退不得计为该精度胜出。可用开关退回已验证的 BF16。 |
| 单档超过 BF16 | 事先固定至少一个代表性的长上下文、同并发负载，INT8 和 INT4 各自的输出 tok/s 相对原生全 BF16 的配对吞吐比置信下界均大于 1.00，TTFT/TPOT P95 同时满足预设 SLO 和相对 BF16 的退化上限。另报短请求与低并发，以便标明加速交叉点。只读、完整 step 和整模服务逐级报告。 |
| 容量下超过 BF16 | 若声明容量收益，固定总 KV 字节和 SLO 后，报告最大可持续达标到达率、成功请求/s 和减少的抢占或重算。该项单列。 |
| 混批 | 单档过关后，同实例、同 decode step 证实固定配置的 BF16/INT8/INT4 混批。另报混批相对原生全 BF16 的吞吐与尾时延，以及不同精度比例的收益区间。 |

引擎过关后，再按整题到达、模型请求、工具调用与重试评估 Harness。项目级建议目标仍为整题平均端到端耗时下降至少 10%，成功率差的单侧 95% 置信下界不低于 −2 个百分点，最终用独立留出复验。

## 每轮交付

在 MixPrecision PR 或仓库实验记录里保留候选树、父节点、各仓 SHA、配置与数据版本、运行命令、卡时、原始指标、精度 trace、启停开关、失败原因和下一处瓶颈。结论分别写清 INT8、INT4 和混批是否超过 BF16，以及胜出所对应的并发、上下文和缓存条件。

## PR #35 第二轮后的路线建议

### 先把 INT8 原生分页的单层收益接到代表性负载

- **主线仍是 A。** `230193b` 在 c16/2048 的只读阶段约快 1.88 倍，完整 step 只有 BF16 的 0.828 倍。c16/4096 的完整 step 为 1.195 倍，经 640→128 映射后为 1.166 倍。第三轮 `4b9a24c` 等 910B 回传。优先在 c16/4096 走一次最小整模接线，记录每层命中的 kernel page size、实际 K/V dtype、写入和 FIA。将合成静态逐通道 scale 换成独立模型样本校准的参数，再用留出长文和任务样本验证质量。 [第二轮实测](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8174930254) · [第三轮代码与测试](https://github.com/wei0py/MixPrecision/pull/35)
- **把布局差异和低位宽收益拆开。** A 探针的 BF16 分页用 TND，INT8 用 BNSD。保留现有原生 BF16 作为服务主对照，另尝试用 BF16 BNSD 跑一组相同页表、序列长度、Q heads 和 GQA 形状的只读对照，记录实际 FIA kernel 和 workspace。用完整 step 的独立测量判断是否晋级。前面的 `mixed-3way.jsonl` 63 条都约 1087 字符、固定生成 128 tokens，其实测单列。长负载用模型 tokenizer 和 chat template 固定实际 token 数，例如上下文上限 4096 时使用 3968 prompt tokens 和 128 输出 tokens，回传 decode 时活跃请求数与 KV 长度分布。 [BF16 TND 探针](https://github.com/wei0py/vllm-ascend/blob/4b9a24ceda44ae3a10d4dc8f91af7841aad592d7/benchmarks/paged_c8_decode.py#L199-L228) · [INT8 BNSD 算子调用](https://github.com/wei0py/vllm-ascend/blob/4b9a24ceda44ae3a10d4dc8f91af7841aad592d7/vllm_ascend/attention/paged_c8.py#L116-L153)
- **写入 C 继续独立测。** `7d5e626` 已使用与 PR #34 实测相同的 FP32 倒数乘法。先核对 code/scale 的逐位结果，然后在同构建上仅切写入开关。补一次 16 请求、不同尾块长度的 smoke，避免四请求算子用例漏掉整批 gather 的写回问题。 [C 的舍入实现](https://github.com/wei0py/vllm-ascend/blob/7d5e6269719ec4e18e1d72f833c57f0428ff211b/vllm_ascend/ops/triton/mixed_kv_decode.py#L16-L27) · [PR #34 c16 实机复测](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174491959)

### 新候选 1：用原生分页读取动态 INT8 scale

独立于 A 的静态校准方案。沿用当前逐 token/head INT8 码值和 FP32 scale，将两份 scale 页组织为 `[物理页数, KV heads, 页内 tokens]`。公开 IFA tiling 有按物理页读取该布局的 mode 5。先在目标 CANN 9.3 和 910B 上给 ND 探针分别设置 K/V antiquant mode 5，用 c1/129、128-token 页和非单调 block table 做最小兼容性验算，再测 c16/4096。每个 token/head 设置不同 scale，与由同一份码值及 scale 还原的 BF16 页对照。若 ABI 或目标形状拒绝该模式，记录 tiling 错误，静态 A 仍可推进。 [公开 IFA scale 页形状与 mode 5](https://github.com/Ascend/MindIE-SD/blob/a34c4ef4924b4d2c50f7b3316161ed4d4cc314a0/csrc/ops/incre_flash_attention/op_host/incre_flash_attention_tiling.cpp#L1338-L1421)

### 新候选 2：用 W4A16 Cube 算子直接消费 INT4 打包页

`5582e3f` 的单层融合路径比 BF16 慢约 400–862 倍，`d1aa41e` 的 `tl.dot` 正在复测。另开一个原生算子原型，利用 Atlas A2 公开的 `npu_weight_quant_batchmatmul` INT4 packed 输入。先用 ND 页测一个 GQA 组和一个 128-token tile，QK 的矩阵维度为 `[4,256] × [256,128]`，PV 为 `[4,128] × [128,256]`。QK 的右矩阵取 `K_codesᵀ`，token 的 K scale 是右矩阵输出列的 scale。PV 将 V 的逐 token/head scale 乘到 softmax 权重上，再乘打包 `V_codes`。Softmax 的分母沿用原始权重，跨页合并保留 FP32 统计量。K/V 按算子要求在写入时形成各自的布局，并计入重排、补齐和工作区成本。Eager 探针优先用 ND，FRACTAL_NZ 的调用限制单独验证。 [Atlas A2 W4A16 接口与约束](https://github.com/Ascend/op-plugin/blob/59d046fd7c7da3fa8fe1c1805df1c0eeebdeb589/docs/en/custom_APIs/torch_npu/torch_npu-npu_weight_quant_batchmatmul.md#constraints) · [PR #35 第二轮实测](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8174930254)

本地用合成的 16Q/4KV/256、129/2048/4096 长度验证分解公式。FP32 结果与先还原 K/V 的参考最大绝对差约 4.2e-7。模拟 BF16 中间写回后相对 L2 为 0.47%–1.02%。在 910B 上先比较同量化值的完整单层 attention，再评估 c4/2048 与 c16/4096，计入 K/V 打包和所有调用。这个本地模拟只验证公式和中间舍入的敏感性。

### 低优先级探索：封页量化与 BF16 尾页

当 A 的逐 token 写入仍占关键路径时，可试把已封口的历史页量化为 INT8，每请求只保留一个未满 BF16 尾页。用同一个 Q 分别读历史和尾页，先验证两条分页算子提供可合并的 LSE，再复用现有 `npu_attention_update` 归并。测 127/128/129 的边界、最长上下文、封页切换、水位和 P95 尖峰，并计入两次 attention、合并和 BF16 尾页占用。按请求内混合 KV 单列容量和吞吐，纯 INT8 验收继续独立计算。 [现有 LSE 合并入口](https://github.com/wei0py/vllm-ascend/blob/624d2b755bcf52bc270dc440a314c7728f6081db/vllm_ascend/attention/utils.py#L808-L827)

### PR #34 的交接

冻结已通过 910B 逐位和 c16 A/B 的 `624d2b7`，作为固定页 gather 可复跑基线。该路径的 gather 仍占设备算子时间的 85.97%。宽分组实测提升 8.8%，达到同轮 BF16 的 42.6%–44.5%。保留 `37717aa` 的 ND 批量读取作为后备叶子；若其他 Agent 接手，只切 `fuse_decode_int8_nd`，先过 c16 逐位门槛，再对照 gather/FIA 和整模。原生分页主线暂时优先。 [实测及 profile](https://github.com/wei0py/MixPrecision/pull/34) · [后备候选和复测入口](https://github.com/wei0py/MixPrecision/blob/16633f70bda308f305a855b3c1649ff1341441fc/mixed-kv-v035/int8-c16-nd/README.md)
