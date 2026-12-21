# 方案一平台联调

同一个批任务在两张 NVIDIA GPU 上启动两个 vLLM 实例。两实例使用相同的 BF16 权重，KV Cache 分别使用 INT4 和 INT8。脚本跑完两组固定精度和一组规则路由后自动退出。

## 第一次提交检查镜像

在平台选择已有的 `vllm-vllm-openai-nightly-ma-image`，分配一张 GPU，上传并解压 `algorithm.zip`。入口选 `main.py`。若平台要求输入完整的启动命令，填写 `python3 main.py`，或使用平台显示的算法入口文件完整路径。

在 Argument 字段填写以下参数。此任务无需挂载模型和数据集。

```text
--mode check
```

在任务日志查看 JSON 报告。报告包括 vLLM 版本、CUDA 构建、可见 GPU、BF16 支持、Triton KV Cache 类型及缺少的目标类型。初步检查通过时，`compatible` 为 `true`，任务以状态码 0 结束。失败时报告会说明缺少的类型或导入错误，任务以状态码 1 结束。若需要保存报告，添加 `--output-dir <平台可写的结果目录>`，脚本会写出 `env-check.json`。

检查通过后，用同一个镜像提交推理任务，验证 INT4 和 INT8 各自能实际加载模型并执行。若需要准备新镜像，项目的基础镜像为 `vllm/vllm-openai:v0.35.0`，该 CUDA 镜像使用 CUDA 13.2，宿主驱动需与其兼容。

## 第二次提交推理任务

| 平台字段 | 填法 |
|---|---|
| 环境 | 通过检查的 vLLM 镜像 |
| 算法 | `algorithm.zip`，入口 `main.py` |
| 测试数据 | `dataset.zip` 中的 `smoke.jsonl` |
| 模型 | `Qwen/Qwen2.5-1.5B-Instruct` 完整模型目录 |
| 算力 | 同一任务容器内 2 张 NVIDIA GPU，支持 BF16，建议每卡 24 GB |
| 结果 | 平台会收集的可写目录 |

从平台查看模型、数据和结果的实际容器内路径。下面的路径用于演示。Argument 字段只填写参数。若平台按数组逐项接收 argv，将参数名和值分别作为一个元素。

```text
--mode dual --model-dir /models/qwen --dataset /data/smoke.jsonl --output-dir /output
```

`--model-dir` 传入直接包含 `config.json` 的解压后目录，`--dataset` 传入解压后的 JSONL 文件，`--output-dir` 传入结果目录。如果平台只提供一个数据挂载，可将 `qwen/` 和 `smoke.jsonl` 放到同一个数据资产中，再分别指定两个子路径。

模型需要提前在联网机下载，任务内离线加载。

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir qwen
tar -czf qwen.tar.gz qwen
```

如果只申请到一张 GPU，可分别提交 `--mode 4` 和 `--mode 8`，其余参数保持相同。这两个任务各验证一个固定精度。每次提交使用各自的结果目录，避免同名文件被覆盖。

## 验收

双实例任务写出 `4.jsonl`、`8.jsonl`、`route.jsonl`、`kv4.log` 和 `kv8.log`。每组应生成 12 条结果，路由组的 `bits` 应各有 6 条。服务日志可核对所启用的后端和 KV 类型，也可用于定位启动失败。两个服务只监听容器内的回环地址。

样本覆盖合成中文运维分类和工单检索。每条结果记录实际请求的精度、答案、完全匹配结果和客户端请求耗时。样本用于联调，精度和性能结论需要单独设计正式实验。

## 普通 Docker 运行

如果运行平台要求把算法打进镜像，在仓库根目录运行 `docker build -t mixkv:0.1 algorithm`。该镜像入口已配置为 `main.py`，直接传入相同的参数即可。如果单独挂载算法目录，使用以下命令。

```bash
mkdir -p output
docker run --rm --gpus all --shm-size=8g --entrypoint python3 \
  -v "$PWD/qwen:/models/qwen:ro" -v "$PWD/dataset:/data:ro" \
  -v "$PWD/algorithm:/algo:ro" -v "$PWD/output:/output" \
  vllm/vllm-openai:v0.35.0 /algo/main.py --mode dual
```
