# WiseMLOps 方案一实验

> 本页是飞廉 0.26 / 生产作业说明。现行基线为 vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1，见 [docs/进度.md](docs/进度.md)。飞廉进度已冻结在 [docs/归档-飞廉0.26进度.md](docs/归档-飞廉0.26进度.md)。

## JiuwenSwarm 单精度基线

### 数据和作业配置

内置的 [`agent-baseline.jsonl`](dataset/agent-baseline.jsonl) 是 24 条可复现的合成中文运维样本，每类 6 条，每个难度档 2 条。按需用 `--dataset` 指向 JSONL 或包含 `agent-baseline.jsonl` 的 ZIP。数据生成使用固定随机种子。[数据生成脚本](dataset/generate_agent_baseline.py)

| 任务类型 | 难度变化 | 通过条件 |
|---|---|---|
| `classify` 告警分类 | 单事件、重试后的最终状态、冲突或残留故障 | 正确输出正常或告警 |
| `context_lookup` 上下文检索 | 内嵌 16、64、192 条记录，答案位置轮换 | 返回目标节点的完整工单号 |
| `reasoning` 多步计算 | 两项求和、再扣退回、再加转入 | 返回计算出的整数 |
| `file_lookup` 文件工具 | 工作目录内有 4、12、32 条打乱的记录 | `read_file` 结果含目标校验码，且最终答案正确 |

`mode=agent_baseline` 在每档启动独立实例。同一作业的模型计算 dtype 固定，BF16 和 FP16 的 KV 基线均通过 `auto` 跟随该 dtype。WiseMLOps 默认依次请求 BF16 KV 和 INT8 KV（`int8_per_token_head`），ModelArts 默认只请求 BF16 KV。生产作业可配置 `baseline_parallelism`，让每批实例使用互不重叠的卡组。每档都先做直接模型解码探测和一次 Agent 热身，随后按相同顺序评测。各档独立初始化 JiuwenSwarm 工作区，各任务分别使用临时目录，按相同 `id` 和重复轮次做配对。请求温度固定为 0，各档关闭前缀缓存，模型目录、TP、上下文上限、解析器和超时在一个作业内共用。[生产作业参数](README.md#生产环境-8-卡自动评测) · [ModelArts 参数](README.md#modelarts-开发机)

每档保留探测、热身、逐题结果和服务日志。启动失败或无法解码时记录相应阶段状态，并继续尝试其他精度。任务超时或出错时写入该题结果后继续。报告中的 dtype 为请求值，实际 KV 存储类型需结合引擎日志或运行时 trace 确认。首次单轮 24 题用于兼容性和质量差异探测，报告 P95 时同时查看样本数和指标覆盖数。

### 指标

AgentBench 按环境衡量 Agent 能力，LongBench v2 按任务和输入长度分析正确率，本基线据此按任务类型和难度分组。τ-bench 用可检查的环境状态定义成功，本基线用文件工具返回的证据给文件任务评分。模型侧 TTFT 与 TPOT 采用 DistServe 的指标定义，并从 OpenAI 流式响应取时。[AgentBench](https://arxiv.org/abs/2308.03688) · [LongBench v2](https://arxiv.org/abs/2412.15204) · [τ-bench](https://arxiv.org/abs/2406.12045) · [DistServe](https://arxiv.org/abs/2401.09670)

| 指标 | 计算口径 |
|---|---|
| 答案 EM | 对答案与参考值做 Unicode NFKC 规范化并去除两端空白后完全匹配，分母为全部尝试数。 |
| 完成率、任务成功率 | 完成率衡量 Agent 返回答案且至少有一个成功模型请求。任务成功另外要求答案匹配，文件题还要求工具证据通过。超时和执行失败计入分母。 |
| 工具通过率 | 在工具题中统计模型续轮实际收到的目标文件结果。通过条件为匹配 `read_file` 的调用 ID，且返回含目标校验码。 |
| Agent 延迟 P50/P95 | 从启动任务 CLI 到结束的端到端时间，包含工具、模型与 Agent 开销。记录所有尝试及完成任务的分布。 |
| 模型延迟 P50/P95 | 每次 Chat Completions 转发到上游后直至响应结束的时间。首个含生成内容的流式事件给出 TTFT。首末生成事件间隔除以输出 token 数减一，估算 TPOT。只有满足观测条件的请求参与相应统计。 |
| 请求与用量 | 每题模型调用次数、请求错误、长度截断、输入及输出 tokens，以及各指标的覆盖数。用量来自模型响应。 |
| 串行正确任务/s | 成功任务数除以整档串行测量时间。测量窗口包含失败尝试，排除探测、热身和服务启动。 |
| 相对 BF16 或 FP16 的配对差值 | 同一题同一轮的成功率差，以百分点表示。延迟使用双方均完成的配对，报告逐对延迟差中位数。 |

每档的 `tasks.jsonl` 提供逐题数据，`metrics.json` 提供任务与难度聚合，`probe.json` 和 `warmup.json` 可排查冷启动与接线。根目录的 `report.md` 和 `report.json` 用于比较各档。P95 采用最近秩法，P50 采用中位数。

## 当前环境

根据已运行的 `--mode check` 日志，任务容器为 aarch64，启用了 Ascend 插件并看到了两个 `Ascend910_9382` 设备。镜像内 vLLM 为 `0.28.0+empty`，vLLM-Ascend 为 `0.19.1rc2.dev2002+ge5118d151`。环境检查证实设备和插件可见。模型加载、KV4 和 KV8 实际执行、双池联调、精度与延迟均待平台任务验证。[vLLM-Ascend 对应提交](https://github.com/vllm-project/vllm-ascend/commit/e5118d151)

模型资产为 `omni_rl_data_zck`，其中包含 `model/Qwen3.5-35B-A3B/`。该模型总参数约 35B，每 token 激活约 3B。按 BF16 估算，35B 权重约 70 GB，启动还需要缓存和运行时内存。先用两设备做一个模型实例的 TP=2。是否装得下取决于设备实际内存与模型版本。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)

## 单次提交运行全流程

在同一个任务容器中分配 16 个 NPU 设备，上传新版 `algorithm.zip`，入口选 `main.py`，选中 `omni_rl_data_zck`。用下面的 Argument 一次提交。此例基线用 8 个设备，双池每组 8 个设备。也可设置 TP=4，此时基线用 4 个设备，双池共用 8 个设备。

```text
--mode experiment --backend ascend --tensor-parallel-size 8
```

任务先非交互初始化 JiuwenSwarm。每个阶段从本机 vLLM 的 `/v1/models` 获取实际模型 ID，发送一条直接解码请求，再让 Agent 逐条完成样本。作业先测 BF16 并释放实例。平台提供足够且可切分的 `ASCEND_RT_VISIBLE_DEVICES` 列表时，接着启动两个实例，分别评测全 KV4、全 KV8。两档都完成后，复用这两个实例测混合路由。无法切分设备时，任务顺序探测两档并记录双池跳过的原因。有一档启动或评测失败时，另一档和已完成的阶段仍可保留。

Linux aarch64、CPython 3.12 和 glibc 2.35 或更新版本的离线任务，可上传 `dataset-jiuwenswarm-aarch64-py312.zip` 为数据资产。若挂载的是原始 ZIP，将 `--dataset` 与 `--jiuwenswarm-wheelhouse` 都指向该文件。若平台已解压，将它们分别指向数据目录和其中的 `wheels/` 子目录。已有预装环境时可以通过 `--jiuwenswarm-bin-dir /mount/agent/bin` 指定。各阶段的输出见 [JiuwenSwarm 评测](README.md#jiuwenswarm-评测)。

汇总报告写入 `OUTPUT_DIR/experiment.*/report.md` 和同目录的 `report.json`，服务日志写入 `LOG_DIR` 下同名子目录。任务日志会打印完整路径。报告状态为 `completed`、`partial` 或 `failed`。有任一阶段产出指标时任务成功退出，所有阶段均无指标时以非零状态退出。量化类型仍需在对应日志中核对。

## 任务一 验证 BF16 基线

使用现有镜像和新版 `algorithm.zip`，入口选 `main.py`。选择模型资产 `omni_rl_data_zck` 和同一容器内两个 NPU 设备。采用打包的 12 条中文样本做文本推理。

```text
--mode baseline --backend ascend --tensor-parallel-size 2 --max-model-len 4096
```

当平台注入 `--omni_rl_data_zck /mount/asset` 或 `omni_rl_data_zck=/mount/asset` 时，入口从挂载目录定位模型。若模型实际位于容器内 `/model/Qwen3.5-35B-A3B`，可追加 `--model-dir /model/Qwen3.5-35B-A3B` 覆盖自动解析。其他资产名用 `--model-asset-arg <名字>` 或 `--dataset-asset-arg <名字>` 指定。评测文件也可通过 `--dataset` 传入 JSONL、含 `smoke.jsonl` 的 ZIP，或包含上述文件的目录。

验收为 vLLM 就绪、`baseline.jsonl` 有 12 条结果、`report.json` 和 `report.md` 写入 `OUTPUT_DIR`。在 `LOG_DIR/kv16.log` 核对模型、TP、后端和缓存配置。Qwen3.5 文本请求关闭思考模式，采样温度为 0，最多生成 32 tokens。[Qwen 文本推理设置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/README.md)

## 任务二 分别验证 KV4 与 KV8

基线通过后，用同一型号的两个 NPU、同一权重、同一数据集、同一长度及相同 TP，分别提交两个单实例任务。

```text
--mode 4 --backend ascend --tensor-parallel-size 2 --max-model-len 4096
--mode 8 --backend ascend --tensor-parallel-size 2 --max-model-len 4096
```

这是两次独立提交。程序分别请求 `int4_per_token_head` 与 `int8_per_token_head`，由 Ascend 选择 Attention 后端。上游通用参数支持这两个名称，具体到当前 Ascend 构建和 Qwen3.5 的混合架构，仍需通过模型启动、成功解码及后端日志核验。有一档拒绝、回退或无法确认实际 KV 类型时，报告应把对应档位标成未验证，保留服务错误及版本信息。[vLLM 0.28.0 参数定义](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/cache.py)

## 任务三 双池路由对照

两档都核实能工作后，申请同一个任务容器内至少四个 NPU 设备，每池 TP=2。双池需要平台提供以逗号分隔的 `ASCEND_RT_VISIBLE_DEVICES`，脚本从该列表分配两组互不重叠的设备。现有两设备任务适合逐档探测。

```text
--mode dual --backend ascend --tensor-parallel-size 2 --max-model-len 4096
```

任务用相同的样本依次执行全 KV4、全 KV8 和混合路由。低风险分类发 KV4，工单号精确检索发 KV8。每个实例先预热一次。成功时生成 `4.jsonl`、`8.jsonl`、`route.jsonl`、`report.json` 与 `report.md`。报告展示匹配率、延迟中位数、P95 和截断数。JSON 报告补充了按任务类型的匹配情况和各档请求数。预期混合组每档各 6 条。

## 实测记录

| 阶段 | 当前状态 | 需要保留的结果 |
|---|---|---|
| 镜像检查 | 已在 WiseMLOps 通过 | NPU、镜像软件版本与平台日志 |
| BF16 基线 | 待平台运行 | 12 条结果、报告和 `kv16.log` |
| KV4 和 KV8 | 待核验 | 两档的启动与解码结果、实际缓存类型 |
| 双池路由 | 待两档验证和四设备任务 | 三组报告、两份日志、同一权重版本 |

12 条串行样本适合验证流程。正式实验应固定镜像、模型快照、输入长短分布、并发和设备预算，重复运行并记录实际吞吐、KV 容量和质量变化。
