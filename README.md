# 方案一在 WiseMLOps 上联调

使用 WiseMLOps 模型数据资产 `omni_rl_data_zck` 和 Qwen3.5-35B-A3B 时，按 [平台任务与实验计划](EXPERIMENT.md) 提交。算法 ZIP 自带 48 条联调样本。以下保留小模型和通用平台用法。

在同一容器分配 8 个 NPU 设备的情况下，可通过 `mode=experiment backend=ascend tensor_parallel_size=4 probe_only=true` 一次提交，自动跑 BF16、KV4／KV8 探测及可执行的双池路由对照。

先提交镜像检查任务，识别 WiseMLOps 实际分配的设备。具备 NVIDIA CUDA 和目标 Triton KV 类型时，可以提交原方案的双实例任务。昇腾资源可先提交单实例 BF16 基线，验证模型、数据和输出的完整链路。

华为公开资料介绍了 WiseMLOps 的训练流程。算法包格式、Argument 传递规则、挂载目录和结果收集位置以当前项目页面为准。下文的路径均为示例。[华为终端云 DataOps 白皮书](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/CBG/DataOps-WhitePaper.pdf#page=38)

默认严格验收，首次联调可加 `--probe-only`。仅参数回显不能证明实际 KV 类型。请以 [八卡实验说明](EXPERIMENT.md) 的状态解释为准。

## 使用数据资产中的 vLLM

把适配任务镜像的两份 wheel 放进 `dataset/vllm_runtime/wheelhouse/`，每个包各一份。已有同栈环境准备的 vLLM 和 vLLM-Ascend 安装目录时，可将它们放进 `dataset/vllm_runtime/site-packages/`。两种方式的详细要求见 [运行包说明](dataset/vllm_runtime/README.md)。

在仓库根目录执行 `python3 build.py --with-runtime`，将生成的 `dataset-runtime.zip` 上传为评测数据资产，同时保留原模型资产 `omni_rl_data_zck`。上传新版 `algorithm.zip`，WiseMLOps 入口改用 `start.sh`。若页面需要填写完整命令，使用 `bash start.sh`。

标准数据挂载目录下，Argument 填 `mode=check backend=ascend`。若识别不到运行包，添加 `runtime_dir=/实际挂载路径/vllm_runtime`，也可传未解压的 `dataset-runtime.zip` 路径。使用自定义评测资产参数名时，可以通过 `dataset_asset_arg` 告诉入口该名称。

任务会优先从数据资产加载 vLLM 和 vLLM-Ascend，缺失或校验失败时退出。检查 `env-check.json` 的 `runtime_overlay.module_origins` 和 `vllm_cli` 可确认来源。后续的 `check_inference` 与 `experiment` 沿用同一 Bash 入口和数据资产。

## 第一次提交检查镜像

上传新版 `algorithm.zip`，WiseMLOps 入口选 `start.sh`。每个镜像用一张 NPU，选择同一个模型资产 `omni_rl_data_zck`。该步骤直接检查镜像自带的运行环境，无需 wheel、评测数据或在任务中运行 `build.py`。

```text
mode=check backend=ascend runtime_source=image image_label=a3_test_1
```

`image_label` 可换成便于识别的镜像标签。报告 `OUTPUT_DIR/env-check.json` 对比以下字段。

| 字段 | 内容 |
|---|---|
| `system` | 系统、Python 可执行文件、SOABI、wheel 平台和 glibc |
| `packages` | vLLM、vLLM-Ascend、vLLM-Omni、Torch、TorchNPU 等包的准确版本、实际安装和模块路径、wheel 标签 |
| `declared_stack_requirements` | 包元数据声明的相关版本约束，以及已安装版本是否满足 |
| `ascend` | CANN 安装版本文件、驱动／固件版本线索、可见设备设置和 `npu-smi info` 摘要 |
| `active_runtime` | 实际激活的 vLLM 平台类、Torch ABI、已加载的 CANN／HCCL／Torch 等库 |
| `checks` | CLI、BF16 设备算子和目标模型架构检查的状态、日志和退出码 |

CANN 或驱动信息未挂载时，可能只有部分字段。包元数据约束和 CLI 声明可用来缩小候选范围，实际模型验证仍需看架构检查及生成结果。架构检查不会加载权重，子进程崩溃时仍保留前面采集的版本信息。

镜像通过架构检查后，可以在同一个 `check` 模式里加载真实权重并生成一条短回复。选择能容纳模型的单容器资源；对于当前 Qwen3.5-35B-A3B，以下示例用四个可见 NPU 做 TP=4。

```text
mode=check backend=ascend runtime_source=image check_inference=true tensor_parallel_size=4 max_model_len=4096
```

报告位于 `OUTPUT_DIR/env-check.json`，各项详细日志位于报告的 `log_dir`，优先使用 `LOG_DIR`。`model_config_passed` 表示模型架构检查通过，`bf16_generation_passed` 表示请求 BF16 权重的服务已完成一条实际生成。`failed` 时查看 `checks` 中失败阶段的 `error`、`tail` 和 `log`。CLI 帮助中列出的 KV 类型只表示参数声明，昇腾实际 KV4／KV8 支持仍需用实验核验。

## 切换模型资产或目录

在 WiseMLOps 选择模型资产 `zkl_wulan`，并填写下列 Argument。保持评测数据及运行包的挂载设置原样。

```text
mode=check backend=ascend runtime_source=image model_asset_arg=zkl_wulan model_subpath=/Model_HF/Qwen3.5-4B
```

`model_asset_arg` 对应平台注入的模型资产参数名，`model_subpath` 相对于该资产的根目录，开头的斜杠可以保留。入口会报告实际解析出的模型目录，并检查其中是否有 `config.json`。想使用容器内的完整绝对路径时，传 `model_dir`，它优先于资产和子路径设置。模型选择参数也适用于 BF16 生成、`baseline` 和 `experiment`。

任务可以同时挂载 `omni_rl_data_zck` 和 `zkl_wulan`。入口只用 `model_asset_arg` 选中的资产解析模型，评测资产由 `dataset_asset_arg` 或 `dataset` 选定。其余符合 WiseMLOps 标准挂载形式（`/opt/huawei/dataset/<参数名>`）的资产参数会被接收并忽略。检查报告用 `ignored_asset_args` 记录这些参数名。

## 第二次提交推理任务

| 平台字段 | 填法 |
|---|---|
| 环境 | 通过对应模式检查的 vLLM 或 vLLM-Ascend 镜像 |
| 算法 | `algorithm.zip`，入口 `main.py` |
| 测试数据 | `dataset.zip` 中的 `smoke.jsonl` |
| 模型 | `Qwen/Qwen2.5-1.5B-Instruct` 完整模型目录 |
| 算力 | BF16 基线用单卡，CUDA 双池用同一容器内 2 张 GPU |
| 结果 | 平台会收集的可写目录 |

从平台查看模型、数据和结果的实际容器内路径。下面的路径用于演示。Argument 字段只填写参数。若平台分别接收参数名和值，按界面要求逐项填写。评测文件也可直接传入包含 `smoke.jsonl` 的 ZIP。

昇腾单卡联调使用以下参数。任务让 vLLM 自动选择 Attention 后端，使用 BF16 模型计算和默认 KV 类型，继承 WiseMLOps 分配的设备。输出 `baseline.jsonl` 和 `kv16.log`。

```text
--mode baseline --probe-only --model-dir /models/qwen --dataset /data/smoke.jsonl --output-dir /output
```

镜像检查显示 `backend=cuda` 且 `compatible=true` 时，可提交原方案的双池任务。

```text
--mode dual --probe-only --model-dir /models/qwen --dataset /data/smoke.jsonl --output-dir /output
```

`--model-dir` 传入直接包含 `config.json` 的解压后目录，`--dataset` 传入解压后的 JSONL 文件，`--output-dir` 传入结果目录。如果平台只提供一个数据挂载，可将 `qwen/` 和 `smoke.jsonl` 放到同一个数据资产中，再分别指定两个子路径。

WiseMLOps 提供 `OUTPUT_DIR` 和 `LOG_DIR` 时，可以在 Argument 里省略目录选项。两者都支持环境变量和同名命令行字段，例如 `--OUTPUT_DIR=/output --LOG_DIR=/logs`。结果 JSONL 写入 `OUTPUT_DIR`，vLLM 的 `kv*.log` 写入 `LOG_DIR`。显式的 `--output-dir` 和 `--log-dir` 优先，未指定日志目录时使用结果目录。

模型需要提前在联网机下载，任务内离线加载。

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir qwen
tar -czf qwen.tar.gz qwen
```

通过原方案检查的 CUDA 环境如果只有一张 GPU，可分别提交 `--mode 4` 和 `--mode 8`，其余参数保持相同。每次提交使用各自的结果目录，避免同名文件被覆盖。

## 验收

双实例任务写出 `4.jsonl`、`8.jsonl`、`route.jsonl`、`kv4.log` 和 `kv8.log`。每组应生成 48 条结果，路由组的 `bits` 应为 KV4 18 条、KV8 30 条。服务日志可核对所启用的后端和 KV 类型，也可用于定位启动失败。推理完成后，`report.md` 和 `report.json` 汇总结果。两个服务只监听容器内的回环地址。

样本覆盖分类、检索、变量追踪、算术和选择题，详见 [来源](dataset/SOURCES.md)。每条结果记录实际请求的精度、答案、完全匹配结果和客户端请求耗时。样本用于联调，精度和性能结论需要单独设计正式实验。

## 普通 Docker 运行

仓库内的 Dockerfile 使用 NVIDIA CUDA 基础镜像。需要构建该镜像时，在仓库根目录运行 `docker build -t mixkv:0.1 algorithm`。该镜像入口已配置为 `main.py`，可直接传入参数。已有平台镜像时使用平台任务入口即可。

```bash
mkdir -p output
docker run --rm --gpus all --shm-size=8g --entrypoint python3 \
  -v "$PWD/qwen:/models/qwen:ro" -v "$PWD/dataset:/data:ro" \
  -v "$PWD/algorithm:/algo:ro" -v "$PWD/output:/output" \
  vllm/vllm-openai:v0.35.0 /algo/main.py --mode dual
```
