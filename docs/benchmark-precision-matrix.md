# Harness 混合精度推理 Benchmark 矩阵

当前 vLLM 0.35 的 B0–B4 对照、8B 负载与验收见 [MixKV 方案评测与对比](kv-evaluation.md)。

> **飞廉 0.26 时期的探测口径。** 现行栈与任务见 [进度](进度.md)。本页的 capability / Agent 对照参数针对飞廉入口，尚未按 vLLM 0.35 重写。

项目的目标是在可接受的任务成功率差异内，降低 Agent 任务的平均端到端耗时。比较以相同任务流、模型来源和 NPU 预算下的全 BF16 为基线。每次只切换一个精度维度，再组合已独立通过的候选。

## 1. 精度选择

| 维度 | 决定什么 | 如何选择 |
| --- | --- | --- |
| 权重 W | 权重的存储表示和相应矩阵乘路径 | BF16 原始模型做基线。W8A16、W8A8 等使用由同一原模型导出的兼容量化 checkpoint 和算子，记录格式、受影响层和校准配置。 |
| 激活 A | 线性层等计算使用的中间张量精度 | W8A16 保留 16 位激活，W8A8 量化指定算子的激活。核对剩余层使用的 dtype，尤其是 GDN、归一化和残差。 |
| KV | 普通 attention 历史 K/V 的存储表示 | BF16 基线在此项目通过 `--dtype bfloat16 --kv-cache-dtype auto` 请求，INT8 候选通过 `--kv-cache-dtype int8_per_token_head` 请求。每档从后端和实机日志确认实际类型。Qwen3.5 的 GDN 状态单独记录。 |

910B 现用 Qwen3.5 环境已记录 FP16 的 EZ1001。这里用 BF16 作为 16 位基线，并在 910B、910C 分别验证。权重和激活量化方案参考飞廉所用 Ascend 插件的量化文档，具体组合以模型快照、芯片和实际 kernel 支持为准。[项目进度](https://github.com/wei0py/MixPrecision/blob/47c7ed6899691ccc3dfbc87cbfee7b30a7fe3b38/docs/进度.md) · [Ascend 量化方案](https://github.com/wei0py/feilian/blob/483926ce7a962d74f12821b86540362245bbf951/vllm-ascend/docs/source/developer_guide/Design_Documents/quantization.md)

## 2. 单实例矩阵

| 档位 | 权重和激活 | KV | 要回答的问题 | 启动条件 |
| --- | --- | --- | --- | --- |
| B0 | BF16 / BF16 | BF16 | 同环境的质量、耗时和容量参考是多少？ | 已有结果。每次对照在相同候选镜像上复跑。 |
| K1 | BF16 / BF16 | INT8，逐 token、逐 head | 单独降低 KV 精度的质量、TPOT 和容量变化是多少？ | `f78badc` 已通过首次功能验收。`72b271d` 的 INT8 回归通过。使用 Qwen3.5-4B、TP=1、eager、关闭 prefix cache。 |
| W1 | INT8 / BF16 | BF16 | 单独压缩权重的收益在哪里？ | 有同源 W8A16 checkpoint，并确认目标卡上的权重算子。 |
| W2 | INT8 / INT8 | BF16 | W8A8 的矩阵乘收益能否抵消激活量化开销？ | 有兼容 W8A8 checkpoint。静态和动态版本分别标记。与 B0 比较净收益，与 W1 对照增量时记录两者权重量化方法。 |
| C1 | 通过验收的 W1 或 W2 | INT8 | 模型量化和 KV 量化叠加后，收益和质量如何？ | 飞廉当前的动态 INT8 KV 路径要求无模型量化。这一格待支持。若另测静态 C8，单独标记 scale 来源与布局。 |
| X1 | W4A16 或 W4A8 | BF16 | 进一步压缩模型是否值得？ | 有同源 checkpoint 和对应 kernel 后逐档验证，记录哪些层实际降精度。 |
| X2 | BF16 / BF16 | INT4 或 FP8 E4M3 | KV 进一步压缩是否值得？ | `72b271d` 在 910B4 确认了两档写入、`DecodeOnly` 读回及连续生成。长上下文、Agent 对照和 910C 待验证。 |

探索线使用 Qwen3.5-4B、TP=1。已有 BF16 Agent 结果为成功 9/24，可用于回归和诊断。生产线使用 Qwen3.5-35B-A3B、TP=4，已有 BF16 作业成功 21/24，逐题平均 37.897 秒。生产记录的实际 KV dtype 和镜像标识待从日志补齐。两条线各有自己的 B0。当前 K1 先在单卡验收，生产线需等对应的 TP=4 后端通过。[已有实测记录](https://github.com/wei0py/MixPrecision/blob/47c7ed6899691ccc3dfbc87cbfee7b30a7fe3b38/docs/进度.md) · [INT8 候选配置约束](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/attention/int8_kv_config.py#L38)

探索环境 2026-12-24 作业 `capability.8ppxy7ys` 已含 P0：`feilian910`、Python 3.12.13、CANN 9.1.0、2×910B4、A2、BF16 小矩阵乘通过，实际导入为环境内 `src/`，`vllm` 为 `0.26.0+empty`。同作业的 INT8、FP8 e4m3 和 INT4 均为 `short_failed`（INT8：161002 / EZ0021；后两档：161002 / EZ0020）。未测 `auto`/`bfloat16`。这是未打补丁拷贝。部署 `f78badc` 后的 `capability.ogeshtcq` 汇总 `partial`：`auto` 为 `decoded_unverified`，`int8_per_token_head` 为 `decoded`，FP8 e4m3 与 INT4 仍为 161002 / EZ0020。[首版补丁后探测](进度.md#探索环境补丁后-capability2026-12-24)

部署 `72b271d` 后，INT8、FP8 E4M3、INT4 与 BF16 回归的 20-token 和 131-token 手工探针均生成 8 个 token。后续用该提交复跑完整 P1，并在同一环境跑 B0 和 K1 的 Agent 对照。[第二版实测](进度.md#当前状态) · [Feilian PR #1](https://github.com/wei0py/feilian/pull/1)

```bash
VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ASCEND_ENABLE_AGENT_HINT=0 \
  bash algorithm/run-dev.sh --mode agent_baseline \
    --vllm-path "$FEILIAN_ENV" --model-dir "$MODEL_DIR" \
    --model-dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 \
    --baseline-precisions bf16,int8 --baseline-parallelism 1
```

`FEILIAN_ENV` 指向使用候选提交的 conda 环境目录。只分配同一张卡，顺序执行两档，并记录 `probe.json`、`tasks.jsonl`、汇总报告和引擎日志。首次实机先关闭模型 speculative MTP 和 prefix cache。实际部署对照可再让两组使用各自已验证的最佳配置，同时保留固定配置对照。FP8 KV 通过解码和实际 dtype 核对后，Agent 对照可传 `baseline_precisions=bf16,fp8_e4m3`。更换权重量化 checkpoint 时另起同配置作业，并使用 `quantization` 显式指定已知匹配的 loader，或由模型配置自动识别。[现有 MixPrecision 运行与报告口径](../EXPERIMENT.md#jiuwenswarm-单精度基线)

### 能力探测作业矩阵

每个作业固定一个模型目录、一个计算 dtype、一种服务配置和一组 NPU。作业内仅切换 `kv_cache_dtypes`。两种环境分别运行并保留报告，默认探测 profile 为 eager、V1、关闭 prefix cache。

| 作业 | 模型及计算 dtype | KV 参数 | 目的与需要核对的证据 |
| --- | --- | --- | --- |
| P0 | 无需模型，传入开关 `--inventory-only` | — | 驱动及卡型、Torch/TorchNPU、CANN、Feilian 实际导入位置、BF16 NPU 小矩阵乘、CLI 帮助。 |
| P1 | Qwen3.5-4B BF16，TP=1 | `auto,bfloat16,int8_per_token_head,fp8_e4m3,int4_per_token_head` | 短请求、请求跨 128-token block，检查首写和后续 decode。先用这一组做 BF16 回归与第一轮格式筛选。 |
| P2 | P1 同一模型和同一张卡 | `auto,fp8,fp8_e5m2,fp8_per_token_head,int8_per_token_head` | 补齐 8 位格式，区分 FP8 格式与 scale 粒度。可先挑通过的格式做 1024 和 24576 token 长度对照。 |
| P3 | 与 P1 同源的 W8A16、W8A8-INT8、W8A8-FP8、W4A16 或 W4A8 checkpoint，每个单独运行 | 先 `auto,bfloat16`，再选已经单独验收的低精度 KV | 检查 loader、存储格式、加载内存和连续生成。当前飞廉动态 KV8 候选明确限制无量化模型。 |
| P4 | Qwen3.8-27B 原版和官方 FP8 版，分别运行，选能容纳 BF16 参考组的相同 TP 和卡数组合 | 每个模型先 `auto,bfloat16`，再测 `fp8_e4m3,int8_per_token_head` | 判断官方 FP8 checkpoint 能否在目标 Ascend 镜像加载，并分开验证 KV 格式。以实际报告判断适用性。 |
| P5 | Qwen3.5-35B-A3B，按生产资源 TP=4 | `auto`，通过候选绑定 TP 支持后再加低精度档 | 建立生产同模型参考。记录显存预算、拓扑和 CANN 启动栈。 |
| P6 | 选 P1、P3 或 P5 已通过的一格 | 基线和候选分别运行 | 单独切换 `probe_serving=prefix`、`probe_serving=graph`、`probe_model_runner=2`，或传 `--speculative-config` 验证模型的 speculative MTP。服务启动及解码通过后再核对缓存命中、图回放和实际草稿接受指标。 |

`inventory_only` 使用开关形式 `--inventory_only` 或 `--inventory-only`。`fp8` 是 vLLM 解析的通用参数，`fp8_e4m3` 和 `fp8_e5m2` 可作为明确标注的独立实验。当前 910B/Qwen3.5 记录过 FP16 EZ1001，可用 `model_dtype=float16 kv_cache_dtypes=auto,float16` 开单独兼容性作业复现，正式对照保持 BF16。针对 MLA 的 FP8、TurBoQuant 和 NVFP4 需要与其后端匹配的模型和设备，另建作业；当前 Qwen3.5 普通 attention 主矩阵使用上表的档位。

### 探索环境和作业运行方式

探索环境先做环境预检，再选用实际安装了飞廉候选的 conda 环境。保留平台分配的设备，P1 固定一张卡。

```bash
bash algorithm/run-dev.sh --mode capability --inventory-only \
  --vllm-path "$FEILIAN_ENV"

bash algorithm/run-dev.sh --mode capability \
  --vllm-path "$FEILIAN_ENV" --model-dir "$MODEL_DIR" --model-dtype bfloat16 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.5 --max-model-len 32768 \
  --kv-cache-dtypes auto,bfloat16,int8_per_token_head,fp8_e4m3,int4_per_token_head \
  --probe-contexts 1024,24576
```

作业入口上传 [algorithm.zip](../algorithm.zip)，启动命令用 `bash run-job.sh`。该脚本加载 CANN 和 ATB，采用平台的 `LOG_DIR`。模型 speculative MTP 由 `speculative_config` 独立选择。Argument 示例中的环境路径和模型子路径使用该作业的实际值。可用 `model_dir` 直接选择含 `config.json` 的目录。

```text
mode=capability backend=ascend runtime_source=image vllm_path=容器内飞廉环境目录 model_subpath=/downloaded_models/Qwen3.5-4B tensor_parallel_size=1 gpu_memory_utilization=0.5 model_dtype=bfloat16 max_model_len=32768 kv_cache_dtypes=auto,bfloat16,int8_per_token_head,fp8_e4m3,int4_per_token_head probe_contexts=1024,24576
```

作业环境预检可用 `mode=capability --inventory_only runtime_source=image vllm_path=容器内飞廉环境目录`。入口可覆盖 `MIXKV_JOB_PYTHON`、`MIXKV_CANN_ENV`、`MIXKV_ATB_ENV` 和 `MIXKV_ATB_LIB`。如果 `vllm_path` 指向以 Shell 封装的启动器，增加 `vllm_python=实际启动飞廉的Python` 以采集正确的 runtime 元数据。每格保存 checkpoint 的量化配置、传给 vLLM 的启动命令、服务日志及逐次请求结果。

作业入口通过 P1 后，在相同模型、TP 和镜像下提交 Agent 对照。用实际通过且确认 dtype 的档位设置 `baseline_precisions`，并指向已安装的 JiuwenSwarm。

```text
mode=agent_baseline backend=ascend runtime_source=image vllm_path=容器内飞廉环境目录 model_subpath=/downloaded_models/Qwen3.5-4B tensor_parallel_size=1 gpu_memory_utilization=0.5 model_dtype=bfloat16 max_model_len=32768 baseline_precisions=bf16,int8 baseline_parallelism=1 jiuwenswarm_bin_dir=容器内JiuwenSwarm的bin目录
```

### 结果怎么读

| 证据 | 能判断什么 |
| --- | --- |
| `runtime.json`、`npu-smi.log` 和 `vllm-serve-help.log` | 运行时、驱动、可见卡、BF16 小算子以及 CLI 声明。 |
| `startup_failed` 或 `startup_timeout` | 该模型加该参数的服务未就绪。看对应 `serve-*.log` 区分参数校验、算子库、显存、加载时间和 TP。 |
| `short_failed`、`cross_block_failed` 或 `context_…_failed` | 已有可用端点，错误发生在相应请求。保留 HTTP 错误和诸如 161002、EZ1001 的引擎错误码。 |
| `decoded_unverified` | 请求连续生成成功。结合引擎配置日志、算子或运行时 trace 继续检查实际 KV dtype。 |
| `decoded` 加 `runtime_kv_dtype=int8` | 探测脚本匹配到首版 `f78badc` 的 INT8 写入和 DecodeOnly 读回。 |
| `72b271d` 的 `Ascend quantized KV` | 在 `serve-*.log` 中核对写入与 `state=DecodeOnly` 读回的 `format` 一致。Qwen3.5-4B 的 INT8/FP8 为 256 bytes per head，INT4 为 128。当前 `main` 的探测脚本识别首版 INT8 日志，第二版成功生成时可能报告 `decoded_unverified`。 |

跨块探测显式传 `--block-size 128`，用 `/tokenize` 构造 131-token 输入，并检查服务返回的输入和输出 token 数。如果引擎重设 block size，用其实际大小调整 `probe_block_size` 后复测。对每格保留运行时能力和 Agent 成功率两项证据。能力探测的多档拒绝是矩阵结果，汇总会保留所有已尝试档位和对应日志。

## 3. Harness 路由矩阵

每次用一个已经验收的低精度档位，例如 K1 或 W2。先建立低精度本身的质量与时延基线，再测任务分流。

| 组 | 路由规则 | 比较目的 |
| --- | --- | --- |
| H0 | 全任务 B0 | 同等卡数与请求流下的全高精度基线。 |
| H1 | 全任务使用选定的低精度档 | 测量该档的总体收益和逐题回归，找出适合降精度的任务。 |
| H2 | Harness 给符合条件的简单任务低精度，中等和复杂任务用 B0 | 测量难度分流能否在保持质量的同时缩短耗时。 |
| H3（可选） | 与 H2 相同的低精度比例，按固定随机分配 | 判断难度判定相对机械分流的价值。 |

双实例阶段可用两个端点验证 Harness。总预算固定时，H0 也使用等量 NPU 和相应的全 BF16 拓扑。后续在同一个实例验证 BF16 和 INT8 时，以引擎 trace 确认同一 decode step 的两种实际精度。每个任务记录请求精度、实际精度、各轮耗时、重试和评分。需要升级到高精度时，记录是否以原始 token 上下文在高精度路径重算，以及重算带来的延迟。

## 4. 负载和判定

- **引擎定位。** 固定生成 token 数，采短上下文和接近真实的长上下文，先跑串行，再按相同到达序列做并发回放。记录 TTFT、TPOT、排队、prefill/decode 耗时、NPU 显存峰值、KV 实际占用、GDN 状态和临时反量化缓冲。按实际 prompt token 数和输出 token 数分桶，分开看任务难度和上下文长度。
- **任务评测。** 复用当前 24 题，按任务 ID 和重复轮次配对，固定模型来源、镜像、芯片、卡数、TP、请求流、模板、上下文、超时、工具 fixture 和评分器。局部复跑可交换档位顺序以检查时序噪声。当前 24 题中，每差一题就是约 4.17 个百分点，适合发现兼容性和明显回归。正式判定使用独立的留出任务并覆盖难度、任务类型和上下文长度。
- **决策指标。** 以全体提交任务的成功率和任务平均端到端耗时为主。计入服务排队、Harness、全部模型调用、工具和高精度重试。也报告 P50、P95、超时率、两档共同成功任务的配对耗时和每卡成功任务数，识别快速失败对均值的影响。Agent runner 在 `tasks.jsonl` 写出逐题 `seconds`，新版汇总报告附均值和全体配对耗时差。正式比较前约定成功率允许下降的百分点，按任务对报告成功率差和耗时差的不确定性。

## 5. 飞廉 / vLLM 优化目标

按实验执行时，使用 [飞廉混合精度优化路线与验收矩阵](feilian-optimization-roadmap.md) 中的开发顺序、对照组、实机证据和回退条件。

1. **先建准确的性能画像。** 用 K1 做读写正确性参照。把 Agent E2E 拆到模型等待、prefill、decode、工具和重试。确认真实请求中哪一段占主要时间。
2. **优先验证直接读取 INT8 paged KV 的 decode 路径。** 当前 eager 路径每一步 gather 历史 KV，再物化 BF16 临时张量后运行 FIA。分卡型核对 CANN/TorchNPU 支持的 cache 布局、逐 token/逐 head scale、GQA、block table 和计算 dtype。可用时在 attention 内融合反量化。收益以长上下文 TPOT、峰值显存、并发容量和 Agent E2E 对照验证。若 prefill 或线性层耗时占主导，再按测量决定优先做前缀复用、prefill 或 W8A8。
3. **把精度选择接进请求调度。** 由 Harness 传请求精度，执行端返回实际精度。先用独立实例验证策略，再实现单实例在同一 decode step 共享模型权重、按 KV dtype 分组，并把 dtype 和 scale 布局纳入缓存标识。记录长短请求间排队影响以及升级到高精度的时间成本。
4. **按生产配置复验。** 补齐 TP=4 及该环境实际使用的 graph、prefix cache 和 MTP 组合，再在同样卡数和到达流上验收 H0/H1/H2。引擎能力由飞廉独立后端交付，路由规则由 Harness 维护，MixPrecision 记录配置、提交、镜像和结果。

最终判定以任务成功率约束和平均端到端耗时为准。KV 字节数、tokens/s 和 TPOT 用来解释收益来自哪里。[当前 eager 读路径](https://github.com/wei0py/feilian/blob/f78badcd50e35dc31cea4133cc00724c8771a8f9/vllm-ascend/vllm_ascend/attention/int8_kv_backend.py#L89) · [评测聚合实现](../algorithm/agent_baseline.py)
