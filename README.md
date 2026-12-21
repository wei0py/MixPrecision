# 方案一在 WiseMLOps 上联调

使用 WiseMLOps 模型数据资产 `omni_rl_data_zck` 和 Qwen3.5-35B-A3B 时，按 [平台任务与实验计划](EXPERIMENT.md) 提交。算法 ZIP 自带 48 条联调样本。以下保留小模型和通用平台用法。

在同一容器分配 8 个 NPU 设备的情况下，可通过 `--mode experiment --backend ascend --tensor-parallel-size 4 --probe-only` 一次提交，自动跑 BF16、KV4／KV8 探测及可执行的双池路由对照。

先提交镜像检查任务，识别 WiseMLOps 实际分配的设备。具备 NVIDIA CUDA 和目标 Triton KV 类型时，可以提交原方案的双实例任务。昇腾资源可先提交单实例 BF16 基线，验证模型、数据和输出的完整链路。

华为公开资料介绍了 WiseMLOps 的训练流程。算法包格式、Argument 传递规则、挂载目录和结果收集位置以当前项目页面为准。下文的路径均为示例。[华为终端云 DataOps 白皮书](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/CBG/DataOps-WhitePaper.pdf#page=38)

默认严格验收，首次联调可加 `--probe-only`。仅参数回显不能证明实际 KV 类型。请以 [八卡实验说明](EXPERIMENT.md) 的状态解释为准。

## 第一次提交检查镜像

在任务页选择已有的 `vllm-vllm-openai-nightly-ma-image`，分配该镜像对应的一张加速卡，注册解压后的 `algorithm.zip` 内容。若平台支持直接上传 ZIP，由平台解包。入口选 `main.py`。若平台要求输入完整的启动命令，填写 `python3 -u main.py`，或使用页面显示的入口文件完整路径。

在 Argument 字段填写以下参数。此任务无需挂载模型和数据集。

```text
--mode check
```

保留 WiseMLOps 上的自定义变量即可。若平台把 `sys_*` 系统字段作为命令行参数传入，算法入口会接受这些字段，调度行为由平台管理。`ASCEND_PROCESS_LOG` 可以通过环境变量传入，也可以用 `--ASCEND_PROCESS_LOG=值` 传入，入口会在加载推理环境前设置该变量并传给子进程。

在任务日志查看 JSON 报告。报告包括 vLLM、vLLM-Ascend、PyTorch、TorchNPU 版本，可见设备和导入错误。识别到设备且初步具备基线条件时，`baseline_ready` 为 `true`、任务退出码为 0。`compatible` 表示原方案的 CUDA/Triton 两种 KV 类型通过静态检查。设置 `OUTPUT_DIR` 或添加 `--output-dir <平台可写的结果目录>` 后，脚本也会写出 `env-check.json`。

若 `backend` 为 `unknown`，先核对镜像与资源规格是否匹配。若 `backend` 为 `ascend`，镜像需提供与资源匹配的 CANN、TorchNPU 和 vLLM-Ascend。公开的昇腾 KV 量化示例有各自的模型和硬件条件，当前镜像及 Qwen 模型上的同权重 KV4/KV8 仍需专门验证。[vLLM-Ascend 快速入门](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) · [昇腾 INT8 KV 示例](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/hisparse.html)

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
