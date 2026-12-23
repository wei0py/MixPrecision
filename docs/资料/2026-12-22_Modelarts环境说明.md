# 这台 ModelArts 910B4 机器手册

日期：2026-12-22。只写**这台箱子上已经发生过的事**，不要按上游 MixPrecision / 飞廉 README 的 910C、35B、TP=8 去跑。

当前进度：飞廉 MixKV **BF16 基线 12/12 已通过**。结果在 `mixkv/out-feilian`。下一步是独立 venv 装 MixPrecision JiuwenSwarm，不要装进 `feilian910`。

## 2026-12-23 项目更新

上方“当前进度”和以下正文是 12-22 的快照。项目后续记录以 Grok Build 的 project-context.md、preferences.md、12-23 上传 README，以及 cann-verl-env 的 docs/this_box.md（核对时 origin/main 111aae6）为准；不要用旧快照覆盖新实测。

JiuwenSwarm 已安装到独立 venv：/home/ma-user/work/compile_vllm/jiuwenswarm-venv，wheel 在 jiuwenswarm-wheels；不要安装进 feilian910。手册仍把 mixkv/out-feilian-jiuwen 标为尚未跑，安装完成不等于该评测已运行。

除 direct BF16 的 12/12 外，上传 README 记录了另一组 Agent BF16 基线：Qwen3.5-4B、TP=1、上下文 32768，24/24 任务完成，9/24 成功（37.5%）；Agent 延迟 P50/P95 为 39.191/47.005 秒。不要把它和 direct 12/12 或 out-feilian-jiuwen 混为一谈。

INT8 KV 探测中服务启动成功，但首个请求写 KV 时失败：aclnnScatterPaKvCache 的 key=DT_BFLOAT16、keyCacheRef=DT_INT8，CANN 返回 161002（手册记为 EZ0021），请求 HTTP 500。当前飞廉栈先不要跑 INT8；910B 上 Qwen3.5 不要跑 FP16（EZ1001）。

README 称单实例 INT8 独立后端已实现，仍待实机验收；核对时 cann-verl-env 和 wei0py/feilian 未见对应提交。后续验收需保留首次写入、后续 decode 读取、实际 dtype/scale 和 BF16 回归证据。排查保留 report.json、bf16/tasks.jsonl、int8/probe.json、kv16.log、kv8.log。

生产环境与探索机分开：生产为 8 张 NPU，顺序 TP=4 或两路并行 TP=4。2026-12-23 生产 BF16 Agent 基线已跑通，完成 24/24，成功 21/24。MTP 入口与 ATB 修复已合入；mixkv/start-mtp.sh 需要 source CANN 和 nnal/atb 并加载 libatb.so。WebStudio 保存镜像时 work 盘不进镜像。保存前必须把飞廉源码和 JiuwenSwarm 放进 conda 环境，步骤见下一节。这一步不要再做 `pip install -e`。

## 保存镜像前：把飞廉和 JiuwenSwarm 放进 conda 环境

2026-12-23 核对。后续重建或保存生产镜像时按本节做。work 盘上的源码和 venv 不会进入保存后的镜像。

飞廉包已经装在 `feilian910` 里，`site-packages` 里是指向 work 盘源码的 editable 指针。`cp -a` 只拷源码目录，没有 `.git`。这时再 `pip install -e`，vLLM 的 setuptools-scm 找不到版本；还会按飞廉文档重走编译，可能冲掉已经能用的 A2 构建。拷贝完成后只改指针，不要重装。

1. 若上一轮 `pip` 还在 `Building editable`，先 `Ctrl+C`。
2. 先停掉还在跑的 vllm-ascend（`Ctrl+C`），不要让它重编 kernel。
3. 把 work 盘上的飞廉源码拷到 `feilian910` 环境内的 `src/`。目标目录需要已有 `src/vllm/vllm` 和 `src/vllm-ascend`。
4. 把 `feilian910` 的 `site-packages` 里所有指向旧 work 盘源码的 editable / `.pth` 指针改到新的 `src/`。
5. 用 `feilian910` 的 Python 检查 `vllm.__file__` 和 `vllm_ascend.__file__`。两条都必须落在该环境的 `src/vllm/` 和 `src/vllm-ascend/` 下，不能再指向 work 盘。
6. 把 work 盘上的 `jiuwenswarm-venv` 整目录拷到 conda 的 `envs/jiuwenswarm-venv`。拷过来的 `python` 是二进制，不用改。只改入口脚本的 shebang，使它们指向新 venv 里的 `python`。
7. `jiuwenswarm-init` 的第一行必须是新 venv 的 Python。`jiuwenswarm-process --help` 必须能看到 `--kv-precision-policy`。
8. 用开发机普通用户保存镜像，不要切到 root。
9. 新镜像里的 MTP / ModelArts 作业显式传入 conda 环境路径。ModelArts 入口默认仍从 work 盘找 JiuwenSwarm，保存后的镜像里这条默认路径不存在。

```bash
# 若 pip 还在 Building editable，先 Ctrl+C
# 先停掉还在跑的 vllm-ascend，不要重编 kernel
# 不要执行 pip install -e

CONDA_ENVS=<conda 的 envs 目录>
FEILIAN_ENV="$CONDA_ENVS/feilian910"
OLD_FEILIAN=<work 盘上的飞廉源码目录>
NEW_FEILIAN="$FEILIAN_ENV/src"
PY="$FEILIAN_ENV/bin/python"
SITE="$FEILIAN_ENV/lib/python3.12/site-packages"
OLD_JIUWEN=<work 盘上的 jiuwenswarm-venv>
NEW_JIUWEN="$CONDA_ENVS/jiuwenswarm-venv"

mkdir -p "$NEW_FEILIAN"
cp -a "$OLD_FEILIAN/vllm" "$NEW_FEILIAN/vllm"
cp -a "$OLD_FEILIAN/vllm-ascend" "$NEW_FEILIAN/vllm-ascend"
ls -ld "$NEW_FEILIAN/vllm/vllm" "$NEW_FEILIAN/vllm-ascend"

OLD_FEILIAN="$OLD_FEILIAN" NEW_FEILIAN="$NEW_FEILIAN" SITE="$SITE" "$PY" - <<'PY'
import os
from pathlib import Path
site = Path(os.environ["SITE"])
old = os.environ["OLD_FEILIAN"]
new = os.environ["NEW_FEILIAN"]
for path in site.iterdir():
    if not path.is_file():
        continue
    if "editable" not in path.name.lower() and path.suffix != ".pth":
        continue
    text = path.read_text(encoding="utf-8", errors="surrogateescape")
    if old in text:
        path.write_text(text.replace(old, new), encoding="utf-8")
        print("updated", path.name)
PY

"$PY" -E -c "import vllm, vllm_ascend, pathlib as p; print(p.Path(vllm.__file__).resolve()); print(p.Path(vllm_ascend.__file__).resolve()); print(vllm.__version__)"

cp -a "$OLD_JIUWEN" "$NEW_JIUWEN"
# python 是拷过来的二进制，不用动。只改入口脚本。
# sed 若报 bin/__pycache__ 不是普通文件，可以忽略。
grep -I -l "$OLD_JIUWEN" "$NEW_JIUWEN"/bin/* 2>/dev/null | while read -r script; do
  sed -i "s|$OLD_JIUWEN|$NEW_JIUWEN|g" "$script"
done

head -1 "$NEW_JIUWEN/bin/jiuwenswarm-init"
"$NEW_JIUWEN/bin/jiuwenswarm-process" --help | grep kv-precision-policy
```

核对通过后的 shebang 第一行必须指向 `$NEW_JIUWEN/bin/python`。`--help` 中要出现 `--kv-precision-policy`。探索机上这两项已经核对通过；`sed` 扫到 `bin/__pycache__` 目录时报错可以忽略。

保存后的作业参数：

```text
--vllm-path <conda 的 envs 目录>/feilian910
--jiuwenswarm-bin-dir <conda 的 envs 目录>/jiuwenswarm-venv/bin
```

---



---

## 1. 这台机器是什么

| 项 | 实际值 |
|---|---|
| 平台 | ModelArts 开发机（人已经在容器里，没有 `docker`） |
| 芯片 | **2× Ascend 910B4（A2）** 各 32GB，不是 910C / 9392 |
| 平台分配的物理卡号 | `ASCEND_VISIBLE_DEVICES=4,5` → 进程里逻辑设备是 **0,1** |
| CANN | **9.1.0** + **910b-ops**，路径 `/usr/local/Ascend/cann-9.1.0`（不是 `ascend-toolkit/latest`） |
| 用户 | `ma-user`，CANN 目录属主经常是 root。`torch_npu` 报 owner mismatch **可忽略** |
| 工作目录 | `/home/ma-user/work/compile_vllm` |
| 评测模型 | **Qwen3.5-4B**。35B-A3B ≈ 67GiB，两张 32GB 装不下 |

闸门：`bash scripts/gate_new_image.sh` 要看到 `GO_FEILIAN`（910B + CANN 9.1.0 + 910b-ops + `torch.zeros` 成功）。CANN 9.0 或 A3-ops 不要编飞廉。

---

## 2. Python 与 conda

| 环境 | Python | 干什么 | 不要干什么 |
|---|---|---|---|
| base conda | **3.11** | 几乎不用 | 不要 `PYTHON=python3.12`（PATH 上没有） |
| `verl910`（或登录自动激活的 `verl-cann91-py312`） | **3.12** | 镜像 **vLLM 0.27 A2** 对照；MixKV 入口 python；给 JiuwenSwarm venv 当母本 | 不要 `pip install -e` 飞廉 |
| `feilian910` | 3.12（从 verl910 clone） | 飞廉 **vLLM 0.26.0 + vllm-ascend 0.26.0rc1**，后续改源码只用它 | 不要装 workswarm；不要当日常 activate 去 pip 乱装 |
| `/home/ma-user/work/compile_vllm/jiuwenswarm-venv` | 3.12 venv | MixPrecision WorkSwarm CLI | 不是 conda；不要和飞廉混 |

MixKV 可以在 `verl910` 里跑入口，只要带 `--vllm-path /home/ma-user/anaconda3/envs/feilian910`，serve 仍走飞廉。不必 `conda activate feilian910`。

---

## 3. 路径总表

### 源码与仓库

| 路径 | 内容 |
|---|---|
| `/home/ma-user/work/compile_vllm` | 本仓库工作拷贝（`mixkv/`、`dataset/`、`scripts/`） |
| `/home/ma-user/work/compile_vllm/feilian-main/vllm` | 飞廉 vLLM 0.26 源码（editable） |
| `/home/ma-user/work/compile_vllm/feilian-main/vllm-ascend` | 飞廉 vllm-ascend 0.26.0rc1 源码 |
| `/home/ma-user/work/feilian` | **不要用**，飞廉不在这里 |

上游：[wei0py/MixPrecision `codex/jiuwenswarm-offline-benchmark`](https://github.com/wei0py/MixPrecision/tree/codex/jiuwenswarm-offline-benchmark)、[wei0py/jiuwenswarm `codex/vllm-kv-precision`](https://github.com/wei0py/jiuwenswarm/tree/codex/vllm-kv-precision)。

### 环境与二进制

| 路径 | 内容 |
|---|---|
| `/home/ma-user/anaconda3/envs/verl910` | 0.27 对照。`bin/python`、`bin/vllm` |
| `/home/ma-user/anaconda3/envs/feilian910` | 飞廉。`--vllm-path` 指这里 |
| `/home/ma-user/work/compile_vllm/jiuwenswarm-venv` | JiuwenSwarm venv（脚本创建） |
| `/home/ma-user/work/compile_vllm/jiuwenswarm-wheels` | MixPrecision overlay wheel 目录 |

### 模型、数据、结果

| 路径 | 内容 |
|---|---|
| `/home/ma-user/work/dataset/zzl_dataset_sh/downloaded_models/Qwen3.5-4B` | 正在用的权重 |
| `/home/ma-user/work/compile_vllm/dataset/smoke.jsonl` | 12 条中文运维分类 + 工单号 |
| `/home/ma-user/work/compile_vllm/mixkv/out-feilian` | **已通过** 飞廉 direct 基线 12/12；`baseline.jsonl`、`report.md`、`kv16.log` |
| `/home/ma-user/work/compile_vllm/mixkv/out-feilian-jiuwen` | JiuwenSwarm 结果（尚未跑；不要盖掉 `out-feilian`） |
| `/home/ma-user/work/compile_vllm/mixkv/out` | 镜像 0.27 对照结果 |

一次成功飞廉 KV16 示例：API `http://127.0.0.1:43747/v1`，日志 `mixkv/out-feilian/kv16.log`，served-model-name=`qwen`。端口每次 `serve` 会换。

---

## 4. 已经通过的推理

飞廉 MixKV `--mode baseline --evaluator direct --vllm-path feilian910`：

- TP=1，`max-model-len=4096`，`gpu-memory-utilization=0.5`
- `--language-model-only`（Qwen3.5-4B 有视觉塔）
- thinking 关闭（`enable_thinking: false` / `/nothink`）
- 12/12 完全匹配

KV4 / KV8 / `--mode experiment` **还没在这套飞廉栈上验证**。先不要 dual。

---

## 5. 安装时踩过的坑

### 芯片和 CANN

- 镜像按 910C / `SOC_VERSION=ascend910_9392` 编过 **A3**。910B4 运行时是 **A2**。`Current device type A2 does not match A3` 不要改 `_build_info.py` 糊弄。
- toolkit 会铺空的 `opp/.../ascend910b` 目录。**有目录 ≠ 装了 910B 算子。** A3-ops 上 `torch.zeros(..., device="npu")` 会 `EZ1013` / `ZerosLike`。必须 **910b-ops**，且不能和 A3-ops 混装同一路径。
- CANN 布局是 `/usr/local/Ascend/cann-9.1.0`，不是官方文档的 `ascend-toolkit/latest`。
- 宿主机驱动可以是 `25.5.1`（文档基线 25.2.1）。容器内不要降级 driver。

### conda / 飞廉安装

- **不要**把飞廉 overlay 进 `verl910`。clone 成 `feilian910`。
- `pip install -e` 必须 `--no-deps --no-build-isolation`。否则 vLLM 0.26 会把 torch 拉成 2.11，冲掉 triton-ascend。
- `VLLM_TARGET_DEVICE=empty`，`SOC_VERSION=ascend910b4`，`COMPILE_CUSTOM_KERNELS=1`。
- ModelArts `PIP_INDEX_URL` 经常是 `http://repo.myhuaweicloud.com/...`。不带 `--trusted-host` 时 pip 显示 `versions: none`。清华源同样要 `--trusted-host pypi.tuna.tsinghua.edu.cn`。
- `--no-build-isolation` 缺 `setuptools-rust` / `setuptools-scm` 会编失败。从清华源装这两个，setuptools 钉在 77–80 一带。
- clone 自 verl910 后 `pip check` 会报 fastapi / starlette / triton-ascend / vllm 0.27 冲突。那是 **0.27 旧元数据**。不要为了消红去升 triton / fastapi。
- `vllm-omni` 0.27 vs vLLM 0.26 的 RuntimeWarning、humming `__spec__ is None`、FlashInfer missing：**不是**这次崩溃原因。
- 飞廉 serve 加载插件会 `from transformers import HunYuanVLProcessor`。clone 来的 **5.10.4 没有这个符号**。升到飞廉 pin 的 **5.14.1**，仍 `--no-deps`，不要动 torch。

### MixKV / 脚本

- 从 Origin/GitHub 网页「另存为」`run.sh` 会存成 HTML。第一行必须是 `#!/usr/bin/env bash`。用 `git pull` 或 Raw。
- **不要** `python - <<'PY'` 起 `LLM()` / `vllm serve`。`VLLM_WORKER_MULTIPROC_METHOD=spawn` 需要真实 `.py` 文件。MixKV 走 `vllm serve`。
- MixKV `--vllm-path` 必须是含 `bin/python` 和 `bin/vllm` 的环境根目录。命令是 `[python, -E, vllm]`。

### JiuwenSwarm

- **不要** `pip install workswarm==0.2.10` 完事。官方包没有 `--kv-precision-policy`。
- **不要**上传 `dataset-jiuwenswarm-aarch64-py312.zip`（约 474MB）。那是无网冻结依赖 + 和仓库相同的 12 条样本。有网：pip 装官方 0.2.10，再 `--no-deps` 覆盖 `workswarm-0.2.10+mixprecision.1-py3-none-any.whl`（约 43MB）。
- overlay wheel 在 `/home/ma-user/work/compile_vllm/jiuwenswarm-wheels`。
- **不要**把 workswarm 装进 `feilian910` 或 `verl910`。用 verl910 的 python **当母本**建 `jiuwenswarm-venv`。
- 不要 `--mode experiment`（那是双池 KV4/KV8）。BF16 上换 `--evaluator jiuwenswarm`。

---

## 6. 实际推理要注意的点

### 设备

```bash
unset ASCEND_RT_VISIBLE_DEVICES
# 保留平台的 ASCEND_VISIBLE_DEVICES=4,5
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TRANSFORMERS_VERBOSITY=error
npu-smi info    # Process 必须为空再开新 KV
```

把物理号 `4,5` 写进 `ASCEND_RT_VISIBLE_DEVICES` 会得到非法区间 `[0,0)`，卡看不见。脚本会尽量清掉这种误设。逻辑设备只有 0、1。

停旧进程：**按 `npu-smi info` 的 PID**。崩溃后 worker 常改名 `VLLMWorker_TP`，`pkill python` / `pkill vllm` 会漏杀，HBM 占满下一次 `EE1023`。

### 模型与 serve

| 项 | 要这样 |
|---|---|
| 模型 | 4B，不要 35B |
| TP | 1（两张卡 dual 时每池 TP=1） |
| `max-model-len` | **4096**。1024 时短 prompt 仍会因视觉占位变成 ~993，再加 32 输出 → HTTP 400 |
| 视觉 | Qwen3.5-4B 默认 `--language-model-only`（飞廉 0.26 若没有该 flag，脚本会跳过） |
| thinking | 关。评测体会试 `chat_template_kwargs.enable_thinking=False`、`/nothink`、普通 chat，再 fallback `/v1/completions` |
| 采样 | MixKV 温度 0，基线最多 32 tokens |
| dtype | BF16；KV16 即 `--kv-cache-dtype auto` |
| 前缀缓存 | MixKV 关了 `--no-enable-prefix-caching`，`--enforce-eager` |
| 工具调用 | JiuwenSwarm 才加 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`；0.26 没有这些 flag 时脚本会打印警告并跳过 |

保存镜像前，`vllm.__file__` 必须在 `feilian910` 环境内的 `src/vllm/` 下，不是 site-packages，也不能再指向 work 盘。改 `.py` 后必须杀进程重开，EngineCore 不热更新。改 `csrc/` 才需要 `COMPILE_CUSTOM_KERNELS=1` 重编。保存镜像这一步不要再 `pip install -e`。

### 评测 HTTP

- 400 时看响应体，不要只看状态码。
- 上下文溢出：脚本会缩短 `max_tokens`。
- Agent 失败时 `probe.json` 仍在，先看直接解码是否通。
- JiuwenSwarm 走 `/v1/chat/completions`。placeholder 策略在 `extra_body.agent_hint` 里带 `task_id`、`session_id`、`difficulty`、`policy_id=placeholder-v1`、`requested_kv_precision=bf16`。**各档都请求 BF16**；真正按请求切 KV dtype 飞廉还没接。

### 结果目录不要互相覆盖

| 命令 | 输出目录 |
|---|---|
| 镜像 0.27 direct | `mixkv/out` |
| 飞廉 direct（已通过） | `mixkv/out-feilian` |
| 飞廉 + JiuwenSwarm | `mixkv/out-feilian-jiuwen` |

失败先看对应目录的 `kv16.log` 尾部，Agent 再看 `jiuwenswarm-init.log` / `jiuwenswarm-baseline.log`。

---

## 7. 常用命令

飞廉基线（已通过，复跑前先 `npu-smi`）：

```bash
cd /home/ma-user/work/compile_vllm
unset ASCEND_RT_VISIBLE_DEVICES
export VLLM_WORKER_MULTIPROC_METHOD=spawn
bash scripts/run_mixkv_feilian.sh
```

装 JiuwenSwarm（不占卡，不进 feilian910）：

```bash
PYTHON=/home/ma-user/anaconda3/envs/verl910/bin/python \
  bash scripts/install_jiuwenswarm_mixprecision.sh --online \
  /home/ma-user/work/compile_vllm/jiuwenswarm-wheels \
  /home/ma-user/work/compile_vllm/jiuwenswarm-venv
# 成功：jiuwenswarm-process --help 含 --kv-precision-policy
```

飞廉 + Agent + 精度占位：

```bash
npu-smi info
python mixkv/main.py --mode baseline --backend ascend \
  --vllm-path /home/ma-user/anaconda3/envs/feilian910 \
  --model-dir /home/ma-user/work/dataset/zzl_dataset_sh/downloaded_models/Qwen3.5-4B \
  --dataset dataset/smoke.jsonl \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.5 \
  --evaluator jiuwenswarm \
  --jiuwenswarm-bin-dir /home/ma-user/work/compile_vllm/jiuwenswarm-venv/bin \
  --jiuwenswarm-precision-policy placeholder \
  --output-dir mixkv/out-feilian-jiuwen
```

或 `bash scripts/run_mixkv_feilian_jiuwenswarm.sh`。

---

## 8. 禁止清单

- 不要默认 35B、不要 TP=8、不要 WiseMLOps 那套 16 卡 experiment。
- 不要把物理 NPU 4,5 写入 `ASCEND_RT_VISIBLE_DEVICES`。
- 不要 `pkill python`。
- 不要 `python - <<'PY'` 起 engine。
- 不要飞廉装进 `verl910`，不要 JiuwenSwarm 装进 `feilian910`。
- 不要为消 `pip check` 红字去升 triton-ascend / fastapi。
- 不要 CANN 9.0 编飞廉 0.26。
- 不要把 Origin 网页存成 `run.sh`。
- 保存镜像前不要对已装好的飞廉再做 `pip install -e`，不要让仍在运行的 vllm-ascend 重编 kernel。

更细的飞廉编译步骤见 cann-verl-env 仓库的 `docs/feilian_worktree.md`，版本矩阵见 cann-verl-env 仓库的 `docs/stack_matrix.md`，MixKV 参数见 mixkv/README.md。
