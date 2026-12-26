# MixPrecision 推理评测

**现行基线（2026-12-26 起）**：vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1（wei0py mixkv 分支）。现行任务和实机结果见[项目进度](docs/进度.md)与[项目总索引](docs/项目总索引.md)。评测数据分三栏：引擎压测 [dataset/mixkv-perf](dataset/mixkv-perf/README.md)、无沙箱 Harness [dataset/harness](dataset/harness/README.md)、需要沙箱 [dataset/sandbox](dataset/sandbox/README.md)（当前环境不要跑）。飞廉 0.26 / CANN 9.1 的进度已冻结在 [归档](docs/归档-飞廉0.26进度.md)，下面的 ModelArts / MTP 操作说明仍针对那套环境，尚未迁到 v0.35。

飞廉时期的优化顺序见 [飞廉混合精度优化路线与验收矩阵](docs/feilian-optimization-roadmap.md)。飞廉能力探测作业见 [精度探测矩阵](docs/benchmark-precision-matrix.md)。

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

**mixkv v0.35**：独立 venv 也在 work 盘上，保存镜像同样带不走。把它拷到 conda `envs/mixkv-env`，只改指针，不要 `pip install -e`，不要装进 `feilian910`。[步骤](docs/资料/2026-12-26_mixkv-v0.35-保存镜像.md)

保存镜像前，work 盘不会进入镜像。飞廉已经 editable 安装在 `feilian910` 时，不要再 `pip install -e`：拷贝源码通常没有 `.git`，setuptools-scm 会找不到版本，重编还可能冲掉已能用的 A2 构建。先停掉还在跑的 vllm-ascend，把飞廉源码拷到 `feilian910` 环境内的 `src/`，只改 `site-packages` 里的 editable 指针；再把 JiuwenSwarm venv 拷到 conda 的 `jiuwenswarm-venv` 并改入口脚本 shebang。两条 `__file__` 都不能再指向 work 盘。`jiuwenswarm-process --help` 需包含 `--kv-precision-policy`。用开发机普通用户保存镜像。保存后的作业显式传入 `--vllm-path` 指向 `feilian910`，`--jiuwenswarm-bin-dir` 指向 conda 环境中的 `jiuwenswarm-venv/bin`。完整步骤见 [ModelArts 环境说明](docs/资料/2026-12-22_Modelarts环境说明.md)。

JiuwenSwarm 尚未安装时，可在 ModelArts 容器内用 `verl910` 的 Python 创建独立 venv。以下示例假定 overlay wheel 已下载到开发机的 `jiuwenswarm-wheels/`。[Wheel 所在 Release](https://github.com/wei0py/MixPrecision/releases/tag/untagged-cfdbac99fcb675fc6723)

```bash
cd /home/ma-user/work/compile_vllm
/home/ma-user/anaconda3/envs/verl910/bin/python -m venv jiuwenswarm-venv
jiuwenswarm-venv/bin/python -m pip install 'workswarm==0.2.10'
jiuwenswarm-venv/bin/python -m pip install --no-deps \
  'jiuwenswarm-wheels/workswarm-0.2.10+mixprecision.1-py3-none-any.whl'
```

## 910B / 飞廉能力探测

先用 `capability` 检查实际 vLLM 环境，再让同一个模型顺序试跑各 KV 档。每档启动独立引擎，执行短请求、跨 KV block 连续生成和可选的固定长度输入。该模式无需加载评测集或 JiuwenSwarm。日志分别记录 CLI 声明、启动、请求阶段和能够观测到的实际 KV dtype。

飞廉 `72b271d` 已在 910B4、Qwen3.5-4B、TP=1 上通过 INT8、FP8 E4M3、INT4 和 BF16 回归的短请求与 131-token 探针。[合入 INT8 分支的 Feilian PR](https://github.com/wei0py/feilian/pull/1)

```bash
bash algorithm/run-modelarts.sh --mode capability --inventory-only

bash algorithm/run-modelarts.sh --mode capability \
  --vllm-path "$FEILIAN_ENV" --model-dir "$MODEL_DIR" \
  --kv-cache-dtypes auto,int8_per_token_head,fp8_e4m3,int4_per_token_head \
  --probe-contexts 1024,24576 --max-model-len 32768
```

MTP 上传新版 [algorithm.zip](algorithm.zip)，启动命令填 `bash run-mtp.sh`。下面是单卡 Qwen3.5-4B 的 Argument 示例，按镜像和挂载情况填写环境目录和模型子路径。

```text
mode=capability backend=ascend runtime_source=image vllm_path=容器内飞廉环境目录 model_subpath=/downloaded_models/Qwen3.5-4B tensor_parallel_size=1 gpu_memory_utilization=0.5 kv_cache_dtypes=auto,int8_per_token_head,fp8_e4m3,int4_per_token_head probe_contexts=1024,24576 max_model_len=32768
```

探索环境的默认结果在 `mixkv/out-feilian-capability/capability.*/`，MTP 结果和服务日志在 `LOG_DIR/capability.*/`。先看 `report.md`，再用 `report.json`、`runtime.json` 和各档 `serve-*.log` 核对依据。读取不透明启动器的运行时信息时，可另传 `vllm_python` 指定实际启动服务的 Python。[完整测试矩阵和判定口径](docs/benchmark-precision-matrix.md)

## 生产环境 8 卡自动评测

上传本分支的 `algorithm.zip`，入口选 `main.py`，分配同一容器内的 8 张 NPU，并选择预装 Feilian 和 JiuwenSwarm 的生产镜像。示例使用 `omni_rl_data_zck` 中的 Qwen3.5-35B-A3B 和包内的 24 条评测样本。[算法包](algorithm.zip)

在生产作业的 **Argument** 字段填写下面的参数运行单档 BF16 基线。字段名和模式值都用下划线，参数可写成 `name=value`，也接受 `--name_with_underscores value`。

```text
mode=agent_baseline backend=ascend tensor_parallel_size=4 baseline_precisions=bf16 model_dtype=bfloat16 max_model_len=32768 startup_timeout=1800 jiuwenswarm_bin_dir=/opt/jiuwenswarm/bin runtime_source=image model_subpath=/downloaded_models/Qwen3.5-35B-A3B
```

`model_subpath` 按所选模型资产根目录解析，允许保留开头的 `/`。按资产内实际目录填写。已知容器内的完整路径时也可用 `model_dir`，它优先于 `model_subpath`。`runtime_source=image` 使用镜像预装的 vLLM，镜像内的 Feilian 入口可通过 `vllm_path` 指定。

WiseMLOps 会为挂载的数据资产自动注入参数，例如 `--data_dr=/opt/huawei/dataset/data_dr`。使用内置评测集时，保留平台自动生成的挂载参数即可，入口会跳过未选用的资产。需要用 `data_dr` 作为评测集时，追加 `dataset_asset_arg=data_dr`。挂载目录中可放 `agent-baseline.jsonl`，也可用 `dataset=容器内实际文件路径` 直接指定 JSONL 或 ZIP。

MTP 的启动命令填 `bash run-mtp.sh`。该入口直接把评测报告、逐题结果、探测产物和服务日志写进平台的 `LOG_DIR`。Agent 基线的报告位于 `LOG_DIR/agent-baseline.*/report.md`。可用 `log_dir` 指定日志目录。平台和 Argument 都未指定日志目录时，入口使用当前目录下的 `logs/`。

需要按批次对比三档 KV 精度时，可以使用下面的参数。

```text
mode=agent_baseline backend=ascend tensor_parallel_size=4 baseline_parallelism=2 baseline_precisions=fp16,int8,int4 model_dtype=float16 max_model_len=32768 startup_timeout=1800 jiuwenswarm_bin_dir=/opt/jiuwenswarm/bin
```

| 批次 | 精度 | 示例逻辑 NPU | 每实例 TP | 请求的 KV dtype |
|---|---|---|---:|---|
| 1 | FP16 | `0,1,2,3` | 4 | `auto`，随 `float16` 模型计算 |
| 1 | INT8 | `4,5,6,7` | 4 | `int8_per_token_head` |
| 2 | INT4 | `0,1,2,3` | 4 | `int4_per_token_head` |

第一批两组并行，回收后再运行 INT4。程序使用平台分配的可见设备列表。平台未提供可解析的设备列表时，追加 `npu_devices=0,1,2,3,4,5,6,7`，按实际已分配的逻辑卡号填写。三组同时运行需要至少 12 张卡，可以在资源充足时将 `baseline_parallelism` 改为 `3`。

如果镜像默认的 `vllm` 入口需要覆盖，追加 `vllm_path=实际的Feilian入口` 或指向含 `bin/python` 和 `bin/vllm` 的环境目录。模型资产路径需要覆盖时，追加 `model_dir=包含config.json的目录`。结果默认写入平台的 `OUTPUT_DIR`，也可用 `output_dir` 明确指定。

同一个 `agent-baseline.*/report.md` 和 `report.json` 汇总三档的样本成功率、延迟及相对 FP16 的配对结果。每档有独立的 `tasks.jsonl` 和服务日志。一档启动失败时作业继续执行其他档位，汇总状态会标出失败组。以生产引擎日志或运行时 trace 核验 INT8 和 INT4 实际启用的 KV dtype。

## WiseMLOps 单精度基线

上传本分支的 `algorithm.zip`，入口选 `main.py`。作业包内置 24 条基线样本，覆盖告警分类、上下文检索、多步计算和文件工具调用。需要单独注册数据资产时可用 `dataset.zip`。选择预装了 JiuwenSwarm 的 Feilian 镜像，并挂载模型资产。下面示例用 TP=4 和镜像内的 Feilian 启动器，按实际资源和路径调整。[算法包](algorithm.zip) · [评测数据包](dataset.zip)

```text
mode=agent_baseline backend=ascend vllm_path=/opt/bin/feilian-vllm tensor_parallel_size=4 baseline_precisions=bf16,int8
```

先只验 BF16 时用 `baseline_precisions=bf16`。需要探测 INT4 时用 `baseline_precisions=bf16,int8,int4`。作业默认逐档启动实例，各档用同一批任务。默认每条任务执行一次，可用 `baseline_repeats=3` 做重复测量。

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
mode=experiment backend=ascend tensor_parallel_size=8 dataset=/data/dataset-jiuwenswarm-aarch64-py312.zip jiuwenswarm_wheelhouse=/data/dataset-jiuwenswarm-aarch64-py312.zip output_dir=/output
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
mode=check
```

保留 WiseMLOps 上的自定义变量即可。若平台把 `sys_*` 系统字段作为命令行参数传入，算法入口会接受这些字段，调度行为由平台管理。`ASCEND_PROCESS_LOG` 可以通过环境变量传入，也可以用 `--ASCEND_PROCESS_LOG=值` 传入，入口会在加载推理环境前设置该变量并传给子进程。

在任务日志查看 JSON 报告。报告包括 vLLM、vLLM-Ascend、PyTorch、TorchNPU 版本，可见设备和导入错误。识别到设备且初步具备基线条件时，`baseline_ready` 为 `true`、任务退出码为 0。`compatible` 表示原方案的 CUDA/Triton 两种 KV 类型通过静态检查。设置 `OUTPUT_DIR` 或添加 `--output-dir <平台可写的结果目录>` 后，脚本也会写出 `env-check.json`。

若 `backend` 为 `unknown`，先核对镜像与资源规格是否匹配。若 `backend` 为 `ascend`，镜像需提供与资源匹配的 CANN、TorchNPU 和 vLLM-Ascend。公开的昇腾 KV 量化示例有各自的模型和硬件条件，当前镜像及 Qwen 模型上的同权重 KV4/KV8 仍需专门验证。[vLLM-Ascend 快速入门](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html) · [昇腾 INT8 KV 示例](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/hisparse.html)

## 从数据资产加载 vLLM

把已安装 vLLM 的 Python 环境解包到数据资产目录，使环境根目录包含 `bin/python` 和 `bin/vllm`。环境需要与任务容器的 Linux 架构、Ascend 驱动和 CANN 匹配。算法包直接使用挂载内容，运行所需的 Python 包和本地库需提前准备。

如果资产名为 `vllm_runtime`，环境位于资产根目录下的 `venv/`，可先提交：

```text
mode=check vllm_asset_arg=vllm_runtime vllm_path=venv
```

平台可通过 `--vllm_runtime /挂载目录`、`vllm_runtime=/挂载目录` 或同名环境变量提供挂载路径。环境就位于资产根目录时，省略 `--vllm-path`。已知容器里的绝对路径时，也可单独传入 `--vllm-path /挂载目录/venv`。如果资产提供独立的 vLLM 启动文件，可把路径直接指向可执行文件。

指定路径后，检查会用选定的入口运行 `--version` 和 `serve --help`。两条命令均成功时 `cli_ready` 为 `true`，随后可把相同的路径参数加到 `--mode baseline --backend ascend` 的任务中验证推理。任务未指定外部环境或安装源时，使用镜像里的 vLLM。

## 在任务中安装 vLLM

有网络的任务可在 vLLM 数据资产中提供经过验证的 `requirements-a3.txt`，固定适配目标平台的包版本或标准 wheel 的下载地址。清单应包含适配当前 Python、CPU 架构、glibc 和 CANN 的 vLLM、vLLM-Ascend、TorchNPU 及推理所需依赖。用下面的参数在任务内下载并安装：

```text
mode=check backend=ascend vllm_asset_arg=vllm_runtime vllm_requirements=requirements-a3.txt
```

离线任务可将整套可由 pip 安装的 wheels 放在数据资产的 `wheels/` 下，每个包提供一个匹配的构建：

```text
mode=check backend=ascend vllm_asset_arg=vllm_runtime vllm_wheelhouse=wheels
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
mode=baseline model_dir=/models/qwen dataset=/data/smoke.jsonl output_dir=/output
```

镜像检查显示 `backend=cuda` 且 `compatible=true` 时，可提交原方案的双池任务。

```text
mode=dual model_dir=/models/qwen dataset=/data/smoke.jsonl output_dir=/output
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
mode=baseline backend=ascend evaluator=jiuwenswarm vllm_path=/opt/bin/feilian-vllm jiuwenswarm_precision_policy=placeholder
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
