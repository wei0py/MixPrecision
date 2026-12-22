# MixPrecision 推理评测

## ModelArts 开发机

在已有 CANN 9.1.0 和 Feilian 环境的开发容器内运行。入口使用 `verl910` 或当前激活的 `verl-cann91-py312` 的 Python 3.12，Feilian 从 `/home/ma-user/anaconda3/envs/feilian910` 启动，JiuwenSwarm 使用 `/home/ma-user/work/compile_vllm/jiuwenswarm-venv/bin`。默认模型是 Qwen3.5-4B，TP=1，显存利用率 0.5。

```bash
# 确认 Feilian CLI 和平台分配的卡
bash algorithm/run-modelarts.sh --mode check
# 先用 12 条样本验证 BF16 直推
bash algorithm/run-modelarts.sh --mode baseline --evaluator direct
# 再用 24 条样本跑 BF16 Agent 基线
bash algorithm/run-modelarts.sh --baseline-precisions bf16
```

第一条检查 Feilian CLI 和逻辑卡列表，第二条使用 4096 上下文运行 12 条直推样本。第三条运行 24 条 JiuwenSwarm BF16 基线，结果写到 `mixkv/out-feilian-jiuwen/agent-baseline.*/report.md`。Agent 模式默认 32768 上下文，因为本地捕获的真实 Agent 短题请求含约 23K tokens 的系统提示、工具定义和消息。可用 `--max-model-len` 显式覆盖。需要验证精度占位接线时，在第三条命令后加 `--jiuwenswarm-precision-policy placeholder`。

保留平台的 `ASCEND_VISIBLE_DEVICES`，逻辑设备数按实际分配推导。脚本会处理误复制到 `ASCEND_RT_VISIBLE_DEVICES` 的物理列表。分配到更多卡时，可显式设置 `--tensor-parallel-size`。默认只跑 BF16，后续可用 `--baseline-precisions bf16,int8` 做逐档兼容性探测。直推新结果写入 `mixkv/out-feilian-direct`，历史的 `mixkv/out-feilian` 可独立查看。

使用解压后的算法包时，直接运行其中的 `bash run-modelarts.sh`。可通过 `MIXKV_MODELARTS_PYTHON` 指定入口 Python，通过 `MIXKV_CANN_ENV` 指定 CANN 9.1.0 环境脚本，也可用 `--vllm-path`、`--model-dir` 和 `--jiuwenswarm-bin-dir` 覆盖路径。

JiuwenSwarm 尚未安装时，可在 ModelArts 容器内用 `verl910` 的 Python 创建独立 venv。以下示例假定 overlay wheel 已下载到开发机的 `jiuwenswarm-wheels/`。[Wheel 所在 Release](https://github.com/wei0py/MixPrecision/releases/tag/untagged-cfdbac99fcb675fc6723)

```bash
cd /home/ma-user/work/compile_vllm
/home/ma-user/anaconda3/envs/verl910/bin/python -m venv jiuwenswarm-venv
jiuwenswarm-venv/bin/python -m pip install 'workswarm==0.2.10'
jiuwenswarm-venv/bin/python -m pip install --no-deps \
  'jiuwenswarm-wheels/workswarm-0.2.10+mixprecision.1-py3-none-any.whl'
```

## 生产环境 16 卡并行评测

下面以同一作业容器可见 16 张逻辑 NPU、同一份 Qwen3.5-35B-A3B 权重为例。三档各启动一个 TP=4 实例，并行执行相同的 24 条 JiuwenSwarm 样本。三组实际占用 12 张卡，剩余 4 张预留。容器保留平台设置的 `ASCEND_VISIBLE_DEVICES`，各实例用 `ASCEND_RT_VISIBLE_DEVICES` 选择逻辑卡组。

| 对照组 | 逻辑 NPU | TP | 模型计算 dtype | 请求的 KV dtype |
|---|---|---:|---|---|
| FP16 KV | `0,1,2,3` | 4 | `float16` | `auto`，随模型使用 FP16 |
| INT8 KV | `4,5,6,7` | 4 | `float16` | `int8_per_token_head` |
| INT4 KV | `8,9,10,11` | 4 | `float16` | `int4_per_token_head` |
| 预留 | `12,13,14,15` | — | — | — |

在已加载生产 CANN 环境并预装 JiuwenSwarm 的容器内执行。调整 `FEILIAN_VLLM`、`MODEL_DIR` 和 `JIUWENSWARM_BIN_DIR` 为容器里的实际路径。模型目录应包含 `config.json`。从仓库根目录运行时，入口为 `algorithm/main.py`。从解压后的算法包运行时，入口为 `main.py`。

现有评测入口默认传入 `--dtype bfloat16`。下面的启动器将三组统一设为 `--dtype float16`，因此三组对照只切换请求的 KV dtype。评测入口用 `bf16` 作为 `auto` 档的阶段键，FP16 组的结果在 `fp16/agent-baseline.*/bf16/`。解释该组结果时以实际启动的 `float16` 和引擎日志为准。

```bash
(
  set -euo pipefail
  export FEILIAN_VLLM=${FEILIAN_VLLM:-/opt/bin/feilian-vllm}
  model_dir=${MODEL_DIR:-/model/Qwen3.5-35B-A3B}
  agent_bin=${JIUWENSWARM_BIN_DIR:-/opt/jiuwenswarm/bin}
  output_root=${OUTPUT_DIR:-/output}
  entry=algorithm/main.py
  [[ -f "$entry" ]] || entry=main.py
  mkdir -p "$output_root"
  run_dir=$(mktemp -d "$output_root/kv-tp4.XXXXXX")
  printf '结果目录 %s\n' "$run_dir"

  launcher="$run_dir/feilian-fp16"
  cat > "$launcher" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
args=()
while (( $# )); do
  case "$1" in
    --dtype) args+=(--dtype float16); shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
exec "$FEILIAN_VLLM" "${args[@]}"
SH
  chmod +x "$launcher"

  run_kv() {
    local devices=$1 precision=$2 label=$3
    mkdir -p "$run_dir/$label"
    export ASCEND_RT_VISIBLE_DEVICES="$devices"
    exec python3 -u "$entry" --mode agent-baseline --backend ascend \
      --vllm-path "$launcher" --model-dir "$model_dir" \
      --jiuwenswarm-bin-dir "$agent_bin" --tensor-parallel-size 4 \
      --max-model-len 32768 --baseline-precisions "$precision" \
      --startup-timeout 1800 --output-dir "$run_dir/$label" \
      >"$run_dir/$label/job.log" 2>&1
  }

  run_kv 0,1,2,3 bf16 fp16 & fp16_pid=$!
  run_kv 4,5,6,7 int8 int8 & int8_pid=$!
  run_kv 8,9,10,11 int4 int4 & int4_pid=$!
  pids=("$fp16_pid" "$int8_pid" "$int4_pid")
  stop_jobs() {
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  }
  trap 'stop_jobs; exit 130' INT
  trap 'stop_jobs; exit 143' TERM

  status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  exit "$status"
)
```

每组在自己的目录写入 `job.log` 和 `agent-baseline.*/report.md`，完成后回收对应 vLLM 进程。各组报告使用相同的样本 ID，可对照任务成功率、Agent 延迟、TTFT 和 TPOT。35B 模型的 FP16 权重约 70 GB，每组还要容纳工作区和 KV cache。用各组 `kv16.log`、`kv8.log`、`kv4.log` 及设备侧记录确认实际 cache dtype。INT4 和 INT8 需要生产版本对该模型和 NPU 后端的支持，启动失败或回退的组应保留日志与状态。

## WiseMLOps 单精度基线

上传本分支的 `algorithm.zip`，入口选 `main.py`。作业包内置 24 条基线样本，覆盖告警分类、上下文检索、多步计算和文件工具调用。需要单独注册数据资产时可用 `dataset.zip`。选择预装了 JiuwenSwarm 的 Feilian 镜像，并挂载模型资产。下面示例用 TP=4 和镜像内的 Feilian 启动器，按实际资源和路径调整。[算法包](algorithm.zip) · [评测数据包](dataset.zip)

```text
--mode agent-baseline --backend ascend --vllm-path /opt/bin/feilian-vllm --tensor-parallel-size 4 --baseline-precisions bf16,int8
```

先只验 BF16 时用 `--baseline-precisions bf16`。需要探测 INT4 时用 `--baseline-precisions bf16,int8,int4`。作业在同一设备分配上逐档启动实例，各档用同一批任务。默认每条任务执行一次，可用 `--baseline-repeats 3` 做重复测量。

结果位于 `$OUTPUT_DIR/agent-baseline.*/report.md` 和 `report.json`。报告按精度、任务类型和难度统计答案准确率、任务完成及成功率、工具执行通过率、Agent 和模型请求延迟、TTFT、TPOT、用量及异常。每档的 `tasks.jsonl` 记录逐题结果和逐请求数据。[数据与评分口径](EXPERIMENT.md#jiuwenswarm-单精度基线)

## WiseMLOps 离线评测快速开始

### 下载并挂载资产

用可访问此私有仓库的 GitHub 账号下载两个 ZIP。在 WiseMLOps 作业页按下表注册文件和选择模型资产。

| 文件或资产 | 放到哪里 | 下载位置 |
|---|---|---|
| `algorithm.zip` | 上传为算法包，入口选 `main.py`。页面要求完整启动命令时填 `python3 -u main.py`。 | [算法 ZIP](algorithm.zip) |
| `dataset-jiuwenswarm-aarch64-py312.zip` | 上传为数据资产。包内有 12 条样本和 WorkSwarm 0.2.10 的完整离线依赖，约 474 MB。 | [草稿 Release 附件](https://github.com/wei0py/MixPrecision/releases/tag/untagged-cfdbac99fcb675fc6723) |
| `omni_rl_data_zck` | 选择已有的 WiseMLOps 模型资产，其中有 `model/Qwen3.5-35B-A3B/`。 | WiseMLOps 资产列表 |

任务镜像需要可用的 vLLM 和 vLLM-Ascend。离线数据包适用于 Linux aarch64、CPython 3.12 和 glibc 2.35 或更新版本，容器里的 `python3` 需指向 3.12。完整双池实验使用同一容器内的 16 张 NPU，每池 TP=8，作业从 `ASCEND_RT_VISIBLE_DEVICES` 分配两组设备。

### 双池路由对照作业

假设数据资产原样挂载到了 `/data/`，且 `/output` 是平台收集结果的可写目录。在 WiseMLOps 的 **Argument** 字段粘贴下面一行，按容器里的实际挂载路径调整。

```text
--mode experiment --backend ascend --tensor-parallel-size 8 --dataset /data/dataset-jiuwenswarm-aarch64-py312.zip --jiuwenswarm-wheelhouse /data/dataset-jiuwenswarm-aarch64-py312.zip --output-dir /output
```

- 如果平台已将数据 ZIP 解压到 `/data/agent-benchmark`，使用 `--dataset /data/agent-benchmark --jiuwenswarm-wheelhouse /data/agent-benchmark/wheels`。
- 如果平台未自动注入 `omni_rl_data_zck`，加上 `--model-dir /实际路径/Qwen3.5-35B-A3B`，指向包含 `config.json` 的目录。

在容器终端运行时，先解压 `algorithm.zip` 并进入 `main.py` 所在目录，再执行下面的命令。

```bash
dataset=/data/dataset-jiuwenswarm-aarch64-py312.zip
python3 -u main.py \
  --mode experiment --backend ascend --tensor-parallel-size 8 \
  --model-dir /model/Qwen3.5-35B-A3B \
  --dataset "$dataset" --jiuwenswarm-wheelhouse "$dataset" \
  --output-dir /output
```

作业会离线安装并初始化 JiuwenSwarm，启动和回收 vLLM，探测 BF16、KV4 和 KV8，并用 Agent 评测样本。两档 KV 都完成后会复用两池运行混合路由。汇总位于 `/output/experiment.*/report.md`，同目录还有 `report.json`。任务日志会打印结果和服务日志路径，排查启动或安装失败时可查看 `kv*.log` 和 `jiuwenswarm-init.log`。[平台任务与实验计划](EXPERIMENT.md)

先提交镜像检查任务，识别 WiseMLOps 实际分配的设备。具备 NVIDIA CUDA 和目标 Triton KV 类型时，可以提交原方案的双实例任务。昇腾资源可先提交单实例 BF16 基线，验证模型、数据和输出的完整链路。

华为公开资料介绍了 WiseMLOps 的训练流程。算法包格式、Argument 传递规则、挂载目录和结果收集位置以当前项目页面为准。下文的路径均为示例。[华为终端云 DataOps 白皮书](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/CBG/DataOps-WhitePaper.pdf#page=38)

## 第一次提交检查镜像

在任务页选择已有的 `vllm-vllm-openai-nightly-ma-image`，分配该镜像对应的一张加速卡，注册解压后的 `algorithm.zip` 内容。若平台支持直接上传 ZIP，由平台解包。入口选 `main.py`。若平台要求输入完整的启动命令，填写 `python3 -u main.py`，或使用页面显示的入口文件完整路径。

在 Argument 字段填写以下参数。此任务无需挂载模型和数据集。

```text
--mode check
```

保留 WiseMLOps 上的自定义变量即可。若平台把 `sys_*` 系统字段作为命令行参数传入，算法入口会接受这些字段，调度行为由平台管理。`ASCEND_PROCESS_LOG` 可以通过环境变量传入，也可以用 `--ASCEND_PROCESS_LOG=值` 传入，入口会在加载推理环境前设置该变量并传给子进程。

在任务日志查看 JSON 报告。报告包括 vLLM、vLLM-Ascend、PyTorch、TorchNPU 版本，可见设备和导入错误。识别到设备且初步具备基线条件时，`baseline_ready` 为 `true`、任务退出码为 0。`compatible` 表示原方案的 CUDA/Triton 两种 KV 类型通过静态检查。设置 `OUTPUT_DIR` 或添加 `--output-dir <平台可写的结果目录>` 后，脚本也会写出 `env-check.json`。

若 `backend` 为 `unknown`，先核对镜像与资源规格是否匹配。若 `backend` 为 `ascend`，镜像需提供与资源匹配的 CANN、TorchNPU 和 vLLM-Ascend。公开的昇腾 KV 量化示例有各自的模型和硬件条件，当前镜像及 Qwen 模型上的同权重 KV4/KV8 仍需专门验证。[vLLM-Ascend 快速入门](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) · [昇腾 INT8 KV 示例](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/hisparse.html)

## 从数据资产加载 vLLM

把已安装 vLLM 的 Python 环境解包到数据资产目录，使环境根目录包含 `bin/python` 和 `bin/vllm`。环境需要与任务容器的 Linux 架构、Ascend 驱动和 CANN 匹配。算法包直接使用挂载内容，运行所需的 Python 包和本地库需提前准备。

如果资产名为 `vllm_runtime`，环境位于资产根目录下的 `venv/`，可先提交：

```text
--mode check --vllm-asset-arg vllm_runtime --vllm-path venv
```

平台可通过 `--vllm_runtime /挂载目录`、`vllm_runtime=/挂载目录` 或同名环境变量提供挂载路径。环境就位于资产根目录时，省略 `--vllm-path`。已知容器里的绝对路径时，也可单独传入 `--vllm-path /挂载目录/venv`。如果资产提供独立的 vLLM 启动文件，可把路径直接指向可执行文件。

指定路径后，检查会用选定的入口运行 `--version` 和 `serve --help`。两条命令均成功时 `cli_ready` 为 `true`，随后可把相同的路径参数加到 `--mode baseline --backend ascend` 的任务中验证推理。任务未指定外部环境或安装源时，使用镜像里的 vLLM。

## 在任务中安装 vLLM

有网络的任务可在 vLLM 数据资产中提供经过验证的 `requirements-a3.txt`，固定适配目标平台的包版本或标准 wheel 的下载地址。清单应包含适配当前 Python、CPU 架构、glibc 和 CANN 的 vLLM、vLLM-Ascend、TorchNPU 及推理所需依赖。用下面的参数在任务内下载并安装：

```text
--mode check --backend ascend --vllm-asset-arg vllm_runtime --vllm-requirements requirements-a3.txt
```

离线任务可将整套可由 pip 安装的 wheels 放在数据资产的 `wheels/` 下，每个包提供一个匹配的构建：

```text
--mode check --backend ascend --vllm-asset-arg vllm_runtime --vllm-wheelhouse wheels
```

已知容器内的绝对路径时，可直接传给 `--vllm-requirements` 或 `--vllm-wheelhouse`。任务在临时目录创建独立虚拟环境，执行依赖检查并验证 vLLM 识别到的推理后端。将相同参数带到 `--mode baseline` 即可用新环境跑推理。安装所需磁盘由任务的临时目录提供，可用 `TMPDIR` 指向平台的可写临时盘。

旧镜像日志显示 glibc 2.35 和 CANN 9.1.0。华为仓库发布的 vLLM-Ascend `0.30.0.post2` A3 wheel 标记为 `manylinux_2_38`。在该旧容器上应提供经验证兼容的构建，或选用自带依赖的 A3 镜像。[华为 wheel 索引](https://mirrors.huaweicloud.com/ascend/repos/pypi/variant/vllm-ascend/) · [vLLM Ascend 安装文档](https://docs.vllm.ai/projects/ascend/en/v0.30.0/installation.html)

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
--mode baseline --model-dir /models/qwen --dataset /data/smoke.jsonl --output-dir /output
```

镜像检查显示 `backend=cuda` 且 `compatible=true` 时，可提交原方案的双池任务。

```text
--mode dual --model-dir /models/qwen --dataset /data/smoke.jsonl --output-dir /output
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

双实例任务写出 `4.jsonl`、`8.jsonl`、`route.jsonl`、`kv4.log` 和 `kv8.log`。每组应生成 12 条结果，路由组的 `bits` 应各有 6 条。服务日志可核对所启用的后端和 KV 类型，也可用于定位启动失败。推理完成后，`report.md` 和 `report.json` 汇总结果。两个服务只监听容器内的回环地址。

样本覆盖合成中文运维分类和工单检索。每条结果记录实际请求的精度、答案、完全匹配结果和客户端请求耗时。样本用于联调，精度和性能结论需要单独设计正式实验。

## JiuwenSwarm 评测

### 在 Feilian 镜像中预装精度占位版本

从同一 [GitHub Release](https://github.com/wei0py/MixPrecision/releases/tag/untagged-cfdbac99fcb675fc6723) 下载既有的 `dataset-jiuwenswarm-aarch64-py312.zip` 和新附件 `workswarm-0.2.10+mixprecision.1-py3-none-any.whl`。基础镜像使用 Linux aarch64、Python 3.12、glibc ≥ 2.35，并提供 `python3.12 -m venv`。

```bash
unzip dataset-jiuwenswarm-aarch64-py312.zip 'wheels/*' -d jiuwenswarm-offline
cp 'workswarm-0.2.10+mixprecision.1-py3-none-any.whl' jiuwenswarm-offline/wheels/
docker build --platform linux/arm64 -f algorithm/Dockerfile.jiuwenswarm \
  --build-arg BASE_IMAGE="$FEILIAN_IMAGE" -t feilian-jiuwenswarm:mixprecision.1 \
  jiuwenswarm-offline/wheels
```

`FEILIAN_IMAGE` 填实际的 Feilian 基础镜像地址。构建将 JiuwenSwarm 离线装入 `/opt/jiuwenswarm`，WiseMLOps 作业会自动使用这个环境。已有镜像构建流程也可直接在独立 venv 中通过 `pip install --no-index --find-links /path/to/wheels /path/to/wheels/workswarm-0.2.10+mixprecision.1-py3-none-any.whl` 安装。

在 WiseMLOps 上传本分支的 `algorithm.zip` 后，给预装镜像的 BF16 联调任务添加以下参数。示例假定 Feilian 启动器位于 `/opt/bin/feilian-vllm`，按实际部署补充模型、数据路径和 TP。

```text
--mode baseline --backend ascend --evaluator jiuwenswarm --vllm-path /opt/bin/feilian-vllm --jiuwenswarm-precision-policy placeholder
```

`placeholder` 在每个任务的首次模型调用前按任务文本字符数粗分难度，各档均请求 BF16。Agent Core 在发给 `/v1/chat/completions` 的顶层 `agent_hint` 中携带 `task_id`、`session_id`、`difficulty`、`policy_id` 和 `requested_kv_precision`，同一任务的工具续轮复用该提示。Feilian 在服务端按实例配置执行 BF16 基线。请求级 KV dtype 调度和实机观测要由引擎接入。后续算法替换 fork 中的 `classify_precision()` 即可。[JiuwenSwarm 源码分支](https://github.com/wei0py/jiuwenswarm/tree/codex/vllm-kv-precision)

### 作业内运行

`--mode experiment` 默认使用 `jiuwenswarm-process` 执行每条样本。其他推理模式可加 `--evaluator jiuwenswarm`，例如先用一个 BF16 实例联调。只测模型接口时可以加 `--evaluator direct`。Agent 模式默认上下文上限为 16384，可按工具提示词长度和设备内存调整 `--max-model-len`。Qwen3.5 默认启用 `qwen3_coder` 工具调用解析器，其他模型可传 `--tool-call-parser`。

作业优先使用 `PATH` 中的 `jiuwenswarm-init` 和 `jiuwenswarm-process`，也支持 `--jiuwenswarm-bin-dir /mount/agent/bin`。镜像缺少这两个命令时，作业用 Python 3.11–3.13 在临时环境安装 `workswarm==0.2.10`。离线作业可传 `--jiuwenswarm-wheelhouse /mount/agent/wheels`，该目录需有适配任务平台的 WorkSwarm 及完整依赖。

整包下载和挂载方式见 [WiseMLOps 离线评测快速开始](#wisemlops-离线评测快速开始)。

初始化使用独立的临时工作区和非交互输入。每个实例使用单独的本地端口，作业从实际监听地址的 `/v1/models` 获取模型 ID，并通过 CLI 参数传给 Agent。密钥环境变量为 `VLLM_API_KEY=local`。公开版 WorkSwarm 0.2.8–0.2.10 会拒绝非交互的 `--output json`。作业识别该错误后读取 CLI 文本并生成同样的 JSONL 行，`agent_output_format` 字段记录所用格式。CLI 启动和模型任务耗时都计入 Agent 延迟。

各阶段的 `probe.json` 记录直接解码结果和实际端点。`<阶段>.jsonl` 记录 Agent 答案和评分，`jiuwenswarm-init.log` 与 `jiuwenswarm-<阶段>.log` 位于服务日志目录。Agent 初始化或任务失败时，已产生的解码探测文件可用于排查。每实例启动等待和每个 Agent 任务的超时分别用 `--startup-timeout` 和 `--agent-timeout` 调整，单位为秒。

## 普通 Docker 运行

仓库内的 Dockerfile 使用 NVIDIA CUDA 基础镜像。需要构建该镜像时，在仓库根目录运行 `docker build -t mixkv:0.1 algorithm`。该镜像入口已配置为 `main.py`，可直接传入参数。已有平台镜像时使用平台任务入口即可。

```bash
mkdir -p output
docker run --rm --gpus all --shm-size=8g --entrypoint python3 \
  -v "$PWD/qwen:/models/qwen:ro" -v "$PWD/dataset:/data:ro" \
  -v "$PWD/algorithm:/algo:ro" -v "$PWD/output:/output" \
  vllm/vllm-openai:v0.35.0 /algo/main.py --mode dual
```

## 作业脚本

| 脚本 | 职责 |
|---|---|
| `main.py` | 解析提交参数，定位模型、数据集和 vLLM 环境，执行环境检查或启动作业。 |
| `run.sh` | 启停 vLLM，等待 `/v1/models` 就绪，并按设备布局调度 BF16、KV4、KV8 和路由阶段。 |
| `agent.py` | 安装或查找 JiuwenSwarm，初始化工作区，调用 Agent 并读取答案。 |
| `evaluate.py` | 加载样本，探测直接解码，执行和评分评测，生成阶段报告与实验汇总。 |
