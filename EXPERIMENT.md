# WiseMLOps 方案一实验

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
