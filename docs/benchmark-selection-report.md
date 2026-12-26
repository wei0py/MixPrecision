# MixPrecision Benchmark 选型报告

调研日期 2026-12-25 · 飞廉 / vLLM 推理服务、JiuwenSwarm Harness 与隔离执行环境

> **选型进行中，尚未全部冻结。** 本报告写于飞廉 0.26 语境。2026-12-26 起现行基线为 vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1。同 batch 混精度的引擎压测负载已写入 [dataset/mixkv-perf](../dataset/mixkv-perf/README.md)。无沙箱质量题已写入 [dataset/harness](../dataset/harness/README.md)；需要沙箱的基准只留 [dataset/sandbox](../dataset/sandbox/README.md) 的 FETCH，当前环境不能跑。飞廉期进度见 [归档](归档-飞廉0.26进度.md)。

## 首期采用什么

| 要回答的问题 | 推荐基准 | 采用方式 |
| --- | --- | --- |
| BF16 与 INT8 真正同批后，容量、排队与 decode 有何变化？ | **vLLM Bench Serve + 飞廉运行时探针** | 首期必跑。用可控长度、并发和精度比例定位收益，trace 验证同一实例、同一 forward 内两档的物理 KV 读写。 |
| 有大量重复前缀、工具等待和连续会话时，收益能否保留？ | **AgentX 或 AIPerf 回放** | 首期补充。优先选当前模型窗口能容纳的多轮轨迹，分别测冷、暖前缀。用固定历史、输出长度和工具等待隔离服务层影响。 |
| Harness 选档后，整题成功率与平均耗时有何变化？ | **τ²-Bench 文本 Retail + 本地 24 题** | Retail 是主闭环。先做英文单域，再以 Telecom 或中文 Retail 扩充。24 题每次发布跑回归。 |
| 质量退化具体出现在哪里？ | **BFCL 多轮 + RULER** | 按工具参数、调用顺序、精确检索位置与上下文长度分桶。LongBench v2 补真实长文理解。 |
| 写代码、跑命令、跨应用操作是否仍能完成？ | **独立沙箱赛道** | SWE-bench Verified 小样打通，SWE-bench Pro V2 做代码留出验证。Terminal-Bench 或 Claw-Eval 根据业务范围择一扩充。 |

推荐程度按本项目首期用途分级。**5/5** 为主验收或必跑回归，**4/5** 为高价值诊断或第二阶段验证，**3/5** 为特定条件下补充，**2/5** 为协议或外部参照，**1/5** 为当前范围外。公开成绩采用有出处的代表点，保留版本、模型、脚手架和运行条件。不同榜单的成功定义、采样预算、硬件与统计量各异。飞廉的项目指标是**同卡数、同任务到达流下，相对全 BF16 的平均 Agent 端到端耗时和任务成功率**。[飞廉项目目标](进度.md#项目目标) · [飞廉优化路线](feilian-optimization-roadmap.md)

## 1. 推理引擎与服务回放

本组负载通过推理 API 或引擎接口发送，运行时可使用现有飞廉容器。表中可控压测用于归因，公开轨迹用于验证负载代表性，行业提交用于对照测量协议。

| Benchmark | 包含的任务或负载 | 公开的主流引擎表现 | 对 MixPrecision 的适用性 |
| --- | --- | --- | --- |
| **vLLM Bench Serve / Sweep / Throughput** | 在线流式聊天生成、随机长短请求、ShareGPT 和重复前缀负载。Serve 测固定到达率或并发下的 TTFT、TPOT、吞吐、SLO goodput。Sweep 扫条件。Throughput 补离线批处理。 | vLLM 团队同类随机负载参考。Qwen3.5-397B-A17B-NVFP4，GB200 NVL72，分离 prefill/decode，输入 8192、输出 1024 tokens，公开测试峰值约 **25,000 总 tokens/GPU/s**。该文章用 srt-slurm 体系部署和压测。CLI 的不同数据与形状各有结果。[CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) · [vLLM 基准报告](https://vllm.ai/blog/2026-08-06-qwen35-25k-tps) | **5/5。** 先扫输入长度、并发、两档比例和内存水位。复用 CLI 产生压力，利用项目探针和引擎日志核对真实混批。离线吞吐作为诊断，线上 goodput 走独立验收。 |
| **GuideLLM** | OpenAI 兼容接口，合成或公开数据。并发扫描和负载曲线便于跨引擎复验。 | vLLM 官方 Kimi K3 手册使用 GuideLLM。B300 节点 TP8、8K/1K、8-token DSpark、并发 16、关闭 prefix cache，v0.27.1 → `82a85dc1` 的吞吐 **258.3 → 725.0 tok/s**，平均请求时延 **55.90 → 22.17 秒**。[官方配方和结果](https://vllm.ai/blog/2026-09-13-kimi-k3-performance-optimization) | **3/5。** 若团队已有 GuideLLM，适合作为独立客户端复核性能曲线。第一阶段优先把精度 trace 联调接在现有 runner 上。 |
| **AIPerf + Mooncake / BurstGPT** | AIPerf 接续 GenAI-Perf，支持绝对到达时间、并发、固定时间表和 DAG。Mooncake 公共轨迹给出请求长度、时间和前缀块，覆盖聊天、工具与 Agent。BurstGPT 侧重生产突发及长度分布。 | 同类真实轨迹参考。Downshift 在 vLLM 上对 Qwen3-8B 回放 BurstGPT 到达流，匹配两边完成的 4,262 请求后，相对 FP8 的 exact match 变化 **+0.1 个百分点**。实际问题文本来自该论文使用的推理基准。这是 Downshift 的特定回放，AIPerf 本身没有统一分数。[AIPerf 回放](https://github.com/ai-dynamo/aiperf/blob/main/docs/benchmark-modes/trace-replay.md) · [GenAI-Perf 迁移对照](https://github.com/ai-dynamo/aiperf/blob/main/docs/genai-perf-feature-comparison.md) · [Mooncake 数据](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) · [BurstGPT](https://github.com/HPMLL/BurstGPT) · [Downshift 表 7](https://arxiv.org/html/2612.18060v1#A2.T7) | **4/5。** Mooncake 用于共享前缀和长度分布，BurstGPT 用于过载与尾延迟。回放前报告窗口超限比例，明确是否保留会话和工具等待。对匿名流量另配闭环质量测量。 |
| **InferenceX / AgentX** | InferenceX 比较 vLLM、SGLang 等引擎的吞吐与交互速度。AgentX 选用多轮长上下文、共享前缀和子 Agent 分支流量，支持固定数据与并发。 | vLLM 官方报告 DeepSeek V4 Pro 在 AgentX 最高约 **130K 总 tokens/GPU/s**，另一个模型 MiniMax M3 最高约 **376 tok/s 交互速度**。DeepSeek 示例位于 GB300 NVL72。两项是不同配置的代表点，前缀复用和硬件对总 tokens 指标影响显著。[AgentX 指南](https://github.com/SemiAnalysisAI/agentx-harness/blob/master/docs/tutorials/agentx-mvp.md) · [vLLM AgentX 报告](https://vllm.ai/blog/2026-09-08-vllm-agentx) · [公开结果](https://inferencex.semianalysis.com/agentx) | **4/5。** 最接近连续会话的公共流量画像。先抽当前 32K 上下文可用的分层样本，保留原始 session 和前缀对应关系，披露过滤前后的覆盖。报告 CoRSI 调优前后的 goodput 和缓存命中。 |
| **Codex SWE-bench Pro / FreeInference 公开轨迹** | 编码会话的请求间隔、多轮上下文增长和重复前缀。FreeInference 记录多类 coding/assistant 会话的 token 块与工具调用元数据。回放时可复现服务压力，工具执行移到闭环赛道。 | vLLM 团队在 Codex + GPT-5.4 采集的 SWE-bench Pro 轨迹上，用 Kimi-2.5 NVFP4、12×GB200、1P1D 比较两种缓存配置。引入 Mooncake Store 后吞吐 **3.8×**，P50 TTFT 约为原来的 **1/46**，请求端到端时延约为 **1/8.6**。主要变化是前缀命中率 **1.7% → 92.2%**。[vLLM 与 Mooncake 报告](https://vllm.ai/blog/2026-05-06-mooncake-store) · [FreeInference 轨迹](https://github.com/HarvardMadSys/freeinference_agentic_trace) | **4/5。** 编码赛道成熟后作为真实压力复验。首期可用少量适配窗口的轨迹测升级前缀失效和 KV 重算代价。真实代码修复质量由独立沙箱重新运行。 |
| **MLPerf Inference v6.1 Datacenter** | 标准化 Server、Offline 等场景，有规定的模型、负载、质量或延迟约束及公开提交。覆盖文本生成，也有视觉语言任务。 | v6.1 NVIDIA DGX 8×B300 的 Qwen3-VL-235B-A22B 是 vLLM 集成路径。该 Server 提交归档 **96,578 / 96,578** 样本完成，P95 TTFT **2.89 秒**。同机的 TensorRT-LLM 路径 gpt-oss-120b Server 提交记录 **100,629.85 完成 tokens/s**，模型和运行栈独立。[配置入口](https://github.com/mlcommons/inference_results_v6.1/blob/main/closed/NVIDIA/documentation/commands.md) · [Qwen3-VL 原始结果](https://github.com/mlcommons/inference_results_v6.1/blob/main/closed/NVIDIA/results/B300-SXM-270GBx8_TRT/qwen3-vl-235b-a22b/Server/performance/result_summary.json) · [GPT-OSS 原始日志](https://github.com/mlcommons/inference_results_v6.1/blob/main/closed/NVIDIA/results/B300-SXM-270GBx8_TRT/gpt-oss-120b/Server/performance/run_1/mlperf_log_summary.txt) | **2/5。** 借鉴固定到达、质量门槛、结果验证与日志协议。模型、拓扑和成本差异较大，首期不接入整套提交。 |

## 2. Harness 与质量诊断，无需运行 Agent 生成的程序

这组基准按文本、结构化函数调用或预定义模拟器运行。每次任务重置数据和会话。公开分数有的是整题成功率，有的是直接回答或工具调用评分，后者用来定位精度退化。

| Benchmark | 包含的任务类型 | 公开的 Harness / 模型表现 | 对 MixPrecision 的适用性 |
| --- | --- | --- | --- |
| **τ²-Bench 文本** | Retail 下的查询、改订单和售后，Airline 的预订管理，Telecom 的排障与用户/Agent 双方工具。当前 `text-v1` 将 3 域各 50 题本地化到 6 种语言，共 900 个任务实例。跨语言统计按原始任务聚类。评分按当前任务的数据库、通信或其它奖励条件。 | Recuris 报告以各基准参考 Agent、不加 Recuris 时，Qwen3.5-4B 在 Retail/Airline 分别 **68.0% / 75.3%**，Claude Opus 5 **72.4% / 89.5%**，均为 `avg@4`，四次运行求均值。当前 `text-v1` 官方提交用 `pass@1`。运行时锁版本、任务和模拟器。[当前任务版本](https://github.com/sierra-research/tau2-bench/blob/main/data/tau2/benchmarks/text.json) · [评分协议](https://github.com/sierra-research/tau2-bench/blob/main/docs/leaderboard-submission.md) · [公开对照](https://github.com/Gen-Verse/Recuris#-results) | **5/5。** 英文 Retail 做首个闭环，Telecom 增加多角色与错误恢复，中文 Retail 检验语言迁移。先以 4B 测接线与分布，按目标模型的 BF16 结果定正式样本。 |
| **BFCL 多轮** | 函数选择、参数正确性、并行/API 组合、缺信息与多轮交互。优先选固定可执行函数的 `multi_turn` 和参数用例。 | Allotrope 的 BFCL-v3 工具调用实验，同一个 Qwen3-32B-FP8 模型的 BF16 KV **35.8%**、FP8 KV **34.0%**、AL+KVTuner **32.0%**、AL+KIVI-K4V2 **24.8%**。数字来自该论文实验，BFCL 在线榜有自己的版本和聚合口径。[BFCL 任务与榜单](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) · [Allotrope 表 3](https://arxiv.org/html/2612.14202v1#S7.T3) | **5/5，质量诊断。** 对本项目最直接的公开 KV 精度敏感性证据。固定工具 schema、解析器和调用方式，保留错误分类。用无外部搜索依赖的离线子集做频繁回归。 |
| **RULER** | 13 个合成长上下文任务，含检索、多跳追踪、聚合与问答。可控长度、复杂度和目标线索位置。 | 官方表中的 Qwen3-4B 在 **8K / 16K / 32K 为 93.6 / 91.0 / 87.8**，Qwen3-30B-A3B 为 **97.0 / 95.3 / 92.4**。分数对应各模型自己的评测设置。[RULER 官方表](https://github.com/NVIDIA/RULER) | **4/5。** 最便宜的 KV 质量分桶，便于识别长文精确检索失效。以最终 tokenizer 加聊天模板后的真实长度为准，留出工具定义及生成空间。 |
| **LongBench v2** | 503 道真实长上下文选择题，含单/多文档、长上下文学习、对话历史、仓库理解、结构化数据。 | 官方榜全量 CoT 栏中，Qwen3-235B-A22B-Thinking-2507 **60.6%**、DeepSeek-R1 **58.3%**。仓库给出 vLLM 部署示例，榜单各结果的实际 serving 框架不统一。[官方榜](https://longbench2.github.io/#leaderboard) · [官方评测代码](https://github.com/THUDM/LongBench) | **4/5。** 补真实长输入质量。取目标窗口内的长对话、文档和代码理解子集，按有效长度报告。同一题的截断方式固定，报告子集而非全榜。 |
| **ACEBench** | 中英工具调用，Normal、Special、Agent 三类，覆盖不可行调用、多步推理、状态变化和多轮交互。 | 官方表的 Qwen2.5-Coder-32B-Instruct-local **overall 85.3、Agent 71.5**。GPT-4o-2024-11-20 **overall 89.6、Agent 71.5**。指标为表中小数换算百分制。[ACEBench 官方表](https://github.com/chenchen0103/ACEBench#leaderboard) | **3/5。** 当中文工具 schema 是上线重点时，加一个冻结子集。日常回归优先 BFCL，避免重复配置两套工具接口。 |
| **VitaBench** | 外卖、到店消费、在线旅行和跨场景任务。模拟读写 API，四类任务各 100 条，按过程 rubric 和结果评估。 | 作者榜的固定评测脚手架中，Gemini 3 Flash（high）跨场景 **32.5%**、外卖 **58.3%**，Claude Opus 4.5（Thinking）分别 **28.5% / 60.5%**，均为 `Avg@4`。[VitaBench 榜单](https://vitabench.github.io/#Leaderboard) · [版本说明](https://github.com/meituan-longcat/vitabench) | **4/5，业务扩展。** 对中文生活服务和多工具切换有代表性。先做单域，固定模拟用户、评估模型及 rubric。开跑前实测裁判波动和额外费用。 |
| **BrowseComp** | 通过搜索定位难找且可核验的短答案，需多次查找、交叉确认。仅用只读搜索 API 的接入可沿用本轨道，固定语料版本利于复现自有对照。 | Kimi K3 发布报告 **91.2%**，启用 300K tokens 上下文压缩触发策略，全 1M 上下文的同模型运行报 **90.4%**。两种预算超出当前 32K 环境。[OpenAI 基准](https://openai.com/index/browsecomp/) · [Kimi K3 结果与上下文说明](https://github.com/MoonshotAI/Kimi-K3) | **2/5。** 网络与搜索结果版本影响可重现性，长搜索预算对当前模型不友好。仅当网页信息搜集成为主要业务时再评。 |
| **MixPrecision 本地 24 题** | 中文运维分类、上下文查工单、多步运算、只读文件工具，各 6 题。 | Qwen3.5-4B + Feilian/Ascend + JiuwenSwarm 全 BF16 记录 **完成 24/24、成功 9/24**，59 次模型请求有 24 次异常。该结果是所调研项目的实际基线。生产环境 Qwen3.5-35B-A3B、TP=4 的 BF16 作业 **完成 24/24、成功 21/24**，作业日志中的平均逐题耗时为 **37.897 秒**，实际 KV dtype 待引擎日志确认。[探索与生产基线](进度.md#当前状态) · [生产逐题记录](进度.md#生产环境-bf16-基线) · [评分方法](../EXPERIMENT.md#jiuwenswarm-单精度基线) | **5/5，工程回归。** 先定位 HTTP、流式中断和上下文错误，再用固定版本做回归。一题占 4.17 个百分点，精度策略的非劣性结论需独立留出集。 |

## 3. 单独调度的沙箱任务

这一组为每个实例提供独立、可重置的执行状态。SWE/Terminal/AppWorld 代码模式需要隔离命令或 Agent 生成代码。WebArena 需要独立的模拟站点和浏览会话。OSWorld 需要可恢复的桌面环境。各组单独记录启动、执行、验证和资源占用。

| Benchmark | 包含的任务类型 | 公开的主流 Harness 表现 | 沙箱与推荐程度 |
| --- | --- | --- | --- |
| **SWE-bench Verified** | 500 条人工筛过的公开仓库 issue，读仓、定位、修改与测试。用官方容器判 patch 是否解决问题，并跑回归。 | 官方归档的 **OpenHands + Claude Opus 4.5 为 388/500＝77.6%**。**mini-SWE-agent 2.4.2 + Gemini 3.5 Flash 为 359/500＝71.8%**。两次是独立公开提交。公开审计记录了测试缺陷与训练暴露。[OpenHands 结果](https://github.com/SWE-bench/experiments/blob/main/evaluation/verified/20251127_openhands_claude-opus-4-5/results/results.json) · [mini-SWE-agent 结果](https://github.com/SWE-bench/experiments/blob/main/evaluation/verified/20260901_mini-v2.4.2_gemini-3-5-flash/results/results.json) · [Verified 审计](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) | **4/5，兼容与回归。** Docker/兼容容器运行。先用参考 patch 和空 patch 验证评分，再固定 30–50 条分仓 pilot。保留用于同版本回归，将正式泛化评估放到 Pro V2 或独立新题。 |
| **SWE-bench Pro V2** | 642 条验证过的公开多仓工程问题，涉及多文件修改、依赖和测试，另有 HARD-51。Harbor 任务含任务镜像、参考 patch 和 verifier。 | V2 官方 release gate 为 **参考 patch 642/642，通过空 patch 0/642**。该记录验证评测系统。旧公开版榜单 **SWE-Agent + Claude Sonnet 4.5 43.72%、SWE-Agent + GPT-OSS-120B 16.20%**，属于旧公开版协议。未取得与 V2 锁定版本同协议、可核对的主流 Harness 成绩。[V2 协议](https://github.com/scaleapi/SWE-bench_Pro-os/tree/main/v2) · [V2 验证](https://github.com/scaleapi/SWE-bench_Pro-os/blob/main/v2/GATE.md) · [旧版公开榜](https://scaleapi.github.io/SWE-bench_Pro-os/) | **4/5，代码留出。** `linux/amd64`，Agent 与 verifier 使用不同沙箱。按任务配置仅放行模型端点。先测 35B BF16 小样，再依据通过率决定规模。记录产出 patch 的任务时间与外部评分时长。 |
| **Terminal-Bench** | 终端中的代码构建、配置修复、数据处理、调试与系统管理。以版本固定的单任务环境和 verifier 判结果。 | Kimi K3 报告中 **Kimi Code + Kimi K3 为 88.3%**，**Terminus 2 + Claude Opus 4.8 为 84.6%**，均为 **2.1** 协议。Recuris 报告的 2.1 参考 Agent + Qwen3.5-4B 为 **10.1% `avg@4`**。另有 Terminal-Bench 4 的第三方 Karotte 移植，Claude Code + Claude Sonnet 5.5 为 **290/325 次通过（89.2%）**，65 题各五次，单次预算八小时。[官方项目](https://www.tbench.ai/) · [Harbor](https://github.com/harbor-framework/harbor) · [Kimi 方法](https://github.com/MoonshotAI/Kimi-K3) · [4B 对照](https://github.com/Gen-Verse/Recuris#-results) · [TB4 移植结果](https://github.com/preferencemodel/terminal-bench-4-traces) | **3/5。** 独立容器执行命令，分开记录 terminal 工具耗时和推理耗时。4B 全量可能接近质量地板，先用较强模型和可完成的固定代码/运维子集。 |
| **AppWorld** | 九类日常应用、457 个 API 的环境，可做邮件、购物、音乐、联系人和跨应用操作。以任务目标和场景目标分开计分。 | 官方原始榜数据，**IBM CUGA + GLM-5.3-Flash 为 93.5 / 92.8**，**SynthAPI + Qwen3.5-27B 为 88.7 / 83.7**，顺序为 `test_normal / test_challenge` 的任务目标完成百分比。[项目与安全边界](https://github.com/StonyBrookNLP/appworld) · [官方榜原始数据](https://github.com/StonyBrookNLP/appworld-leaderboard/blob/main/experiments/outputs/_leaderboard.json) | **4/5，跨应用备选。** 代码模式放进独立 runner。仅通过 MCP/API 调用固定工具时可用隔离的应用实例与数据快照。冻结工具暴露模式，分别记录两种接口的结果。 |
| **Claw-Eval v1.1** | 300 项，含通用办公/通信/运维、状态与多模态任务。支持本地 mock services 与 OpenAI 兼容推理端点。 | Taichu 发布材料的 `general Avg` 中 **ZDTaichu5.0-9B 71.4、Qwen3.5-9B 66.5**，部分评审由 DeepSeek-V4-Flash-0731 模拟/评分。官方榜主指标为三次均通过的 `Pass^3`，需单列。[Claw-Eval 任务与官方协议](https://github.com/claw-eval/claw-eval) · [模型发布评测](https://github.com/Taichu-AI/ZDTaichu5.0-9B) | **3/5。** 更贴近通用 Harness。优先通用办公/运维，暂缓视觉与多媒体。固定容器、权限、工具凭据与评审。独立测试 CLI、文件操作和工具副作用。 |
| **WebArena / BrowserGym** | 购物、论坛、GitLab、内容管理等多站点浏览和写入，最终状态与页面内容判分。BrowserGym/AgentLab 可编排浏览环境。 | AgentLab 2024 年复现日志中，**GenericAgent + Llama-3.1-70B-Instruct 为 18.4%**，BrowserGym 0.3.1 / AgentLab 0.13.3，日志显示完成 811/812 且有执行错误，按该次记录解读。[WebArena](https://github.com/web-arena-x/webarena) · [AgentLab 复现日志](https://github.com/ServiceNow/AgentLab/blob/main/reproducibility_journal.csv) | **2/5。** 本地站点、浏览器会话与数据库快照需独立重置。等浏览器成为核心工具，再用含长页面和多轮动作的子集。 |
| **OSWorld / OSWorld V2** | 桌面应用、文件、设置、多窗口工作流，截图或 UI 操作后由环境验证最终状态。V2 已推出单独版本。 | **Agent S3 72.6%** 为作者在 OSWorld 上报告。**Agent S4 + Qwen3.8-27B 21.3%** 为作者在其固定 OSWorld V2 测试划分上的严格二元成绩。官方 V2.1 发布了独立任务与环境。[Agent S](https://github.com/simular-ai/Agent-S) · [S4 方法与划分](https://github.com/simular-ai/Agent-S/tree/main/agent_s4) · [OSWorld V2](https://github.com/xlang-ai/OSWorld-V2) | **1/5。** VM、桌面动作、视觉模型和截图开销显著。适合后续 GUI 或视觉交互专题。本期主要评文本注意力 KV 与普通工具会话。 |

## 4. 把三组实验分开跑，按同一任务 ID 关联

| 运行单元 | 部署与产物 | 计时边界 |
| --- | --- | --- |
| **推理节点** | WiseMLOps / ModelArts 的 Ascend 飞廉镜像。引擎输出 `request_id`、`step_id`、`forward_id`、实际 KV dtype、页池、KV 字节和算子 trace。压测输出逐请求时间、错误、截断及 SLO goodput。 | 从请求发出到完整流结束。以实际输出统计 TPOT，记录引擎排队与 GPU/NPU 容量。 |
| **无代码执行 Harness runner** | JiuwenSwarm、固定工具模拟环境和评分器。`task_id`、`session_id` 关联分级、工具状态与模型调用。用户模拟器/裁判版本固定，部署位置和时延单列。 | 从预定任务到达时刻至 Agent 完成，包括工具等待、模型调用、重试和上下文重算。并发流从任务到达时开始计队列。 |
| **独立沙箱 runner** | 优先采用与基准镜像匹配的独立 Linux x86-64 runner。Agent 沙箱与 grader 之间按协议传 diff 或证据。ModelArts/WiseMLOps 的 aarch64 NPU 节点提供推理服务。任务容器只经过协议允许的模型连接，冷启动与验证环境可重置。 | 分别记录环境启动、Agent 执行及外部 grader。运行中 `pytest`、shell、浏览、工具 I/O 计入任务耗时。外部独立评分耗时随报告发布。 |

沙箱连通性先用一条参考 patch、一条空 patch 和一条实际模型请求验证。SWE-bench Pro V2 锁定协议允许白名单模型端点，按实际网络路径验证兼容性。若使用改动后的交互或网络协议，把结果标记为自建配对实验。CoRSI 可参考其 `swebench`、`tau_bench`、`terminal_bench` 和 `harbor` 示例，官方将这些外部示例列为 Experimental。候选代码、隐藏评分器和保留测试集用独立路径与身份执行。[SWE-bench Pro V2 运行协议](https://github.com/scaleapi/SWE-bench_Pro-os/tree/main/v2) · [CoRSI 支持矩阵](https://github.com/openJiuwen-ai/co-rsi/blob/develop/docs/en/reference/support-matrix.md) · [既有 aarch64 部署记录](../EXPERIMENT.md#当前环境)

### 最小实验矩阵

1. **引擎先做正确性。** Qwen3.5-4B/TP1，固定模型与 decode 设置。沿用飞廉 `72b271d` 已有的 910B4 BF16/INT8 短请求与 131-token 探针记录，补齐长上下文、取消、回收和 910C 复验，再强制 2–4 个请求形成实际混批。用单档结果验各自路径。任一配对缺少实际 dtype 和同 forward 证据，记为测量未通过。[现有探针](../algorithm/capability.py) · [飞廉单实例探针实测](进度.md#当前状态)
2. **服务测性能曲线。** 固定 2K、8K、24K 等有效输入桶，确保模板、输入和生成之和在窗口内。低精度覆盖从 0%、25%、50%、75% 到 100%。用相同开环到达流测低载、拐点与过载，记录完成量和超时。先关 APC/MTP 做归因，再独立对比缓存及部署优化。长短输出都测，固定预算的吞吐实验与自然结束的闭环实验分别报告。
3. **Harness 先选主闭环。** 冻结 τ² Retail 题单、工具快照与用户模拟器。以全 BF16、全 INT8、同覆盖率随机分流、静态会话精度和 Harness 分级作对照。工具错误、重试、精确参数变化与延迟按题配对。BFCL 和 RULER 用于解释失败。回放只按原历史压力测引擎，真实 Agent 允许因精度变化而改变后续工具与模型调用。
4. **按目标决策放大样本。** 先用分层 pilot 看 BF16 质量地板、超时和精度间的成功/失败翻转。按配对不一致率与希望检出的改善决定留出样本量。建议目标沿用平均任务耗时至少下降 10%、成功率下降最多 2 个百分点，并给出配对置信区间、P95、每卡时成功数和失败耗时。基础设施异常按预定规则复跑并登记，候选引起的错误保留在任务分母。按仓库、任务家族和会话分组切数据，CoRSI 只用开发集和验证集排序。[飞廉验收矩阵](feilian-optimization-roadmap.md)

### 首轮交付顺序

**每次候选**跑飞廉数值与混批探针、24 题 smoke、BFCL/RULER 小样。**每批候选**选一条固定开环轨迹和 τ² Retail 进入 Validation。**冻结版本**复跑独立 Retail/Telecom、另一条公共会话轨迹，以及适配模型的 Pro V2 留出。若 Pro V2 开始阶段的 BF16 成功率过低，先用 Verified 和 Terminal-Bench 诊断环境与 Harness，再决定是否提升模型或缩小到已登记的业务分层。

本报告通过项目代码、官方资料、提交产物和代表性论文对照公开结果。公开示例跨越不同版本与环境。实际 JiuwenSwarm、目标 Ascend 上的飞廉和同批低精度的公开精确对应成绩仍需按本报告协议建立。本轮完成调研与选型，未运行基准或提交作业。
