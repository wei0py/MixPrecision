# ModelArts 上的 MixKV RSI 首轮计划

## 起始版本与目标

首轮固定 Qwen3.5-4B、单 910B4、`TP=PP=DP=1`。从已验证读入的 INT8 ND 路径开始，对比 BF16 的读取与完整 decode 成本，再决定是否接入整模。最终用同一请求负载下三档混批相对全 BF16 的吞吐与时延衡量进展。

| 仓库 | 分支 | 起始提交 |
| --- | --- | --- |
| `wei0py/vllm` | `mixkv/v0.35.0-int4` | [`08bdd9040dae60bc38b6ff925f0237a8b7ba62f3`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) |
| `wei0py/vllm-ascend` | `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`c983223dbd41afa25c1fd24391c47a81c85cbb77`](https://github.com/wei0py/vllm-ascend/commit/c983223dbd41afa25c1fd24391c47a81c85cbb77) |
| `wei0py/MixPrecision` 的 runner 与数据 | 基线快照 | [`656293d617b30826d986019ad717dfef0ad23887`](https://github.com/wei0py/MixPrecision/commit/656293d617b30826d986019ad717dfef0ad23887) |

版本选择基于三组实测。`c983223` 的 INT8 ND 单层读取在 16/4/256、128-token 页、并发 1、上下文 512 上通过。与同量化值 BF16 对照的相对 L2 为 0.35%，真实 INT8 K/V 页占用为 BF16 的一半。`e02037f` 的固定页融合读取适合作为压缩路径对照，同轮质量逐题一致，但三档 mixed 吞吐只有全 BF16 的 28%–30%。`13d022f` 的分页 QDQ 接近 BF16 吞吐，物理 KV 页为 BF16，适合作为原生分页路径的性能参照。所有历史数字都用同卡新跑的基线复核。[ND 复测](https://github.com/wei0py/MixPrecision/pull/29#issuecomment-8149411768) · [固定页融合报告](2026-12-28_mixkv-verified-fused-gather-910B.md) · [分页 QDQ 报告](2026-12-28_mixkv-paged-qdq-fused-decode-910B.md)

## 准备与基线复现

1. 优先复用 ModelArts 已有的两个 checkout，在各自仓库增量拉取，然后按固定 SHA 检出。候选在本地 worktree 隔离，每次保留父提交与候选 SHA。最终在原 Ascend 实验分支上按正常快进更新发布，候选之间用提交区分。首轮将 vLLM 固定在 `08bdd90`，只有调度或页表映射的证据指向核心接口时才改 vLLM。
2. 复用 910B 已验环境。记录镜像标识、CANN `9.3.0.P253`、Python `3.12.13`、torch `2.13.0+cpu`、TorchNPU `2.13.0.post1`、模型与 tokenizer 快照、两仓实际导入路径、构建制品和 SHA。`npu-smi info` 用于确认目标卡和占用。旧 ModelArts `run-modelarts.sh` 入口对应飞廉 0.26 环境，本轮按 v0.35 的环境和 runner 执行。若导入或扩展加载失败，先恢复匹配的基线构建，再让 RSI 开始计分。性能比较在同一张卡顺序执行。[v0.35 环境与构建记录](2026-12-26_mixkv-v0.35_910B实测.md)

在 vLLM 仓库运行前两行，在 vLLM-Ascend 仓库运行后两行。

```sh
git fetch https://github.com/wei0py/vllm.git mixkv/v0.35.0-int4
git switch --detach 08bdd9040dae60bc38b6ff925f0237a8b7ba62f3
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-probe-paged-int8-nd
git switch --detach c983223dbd41afa25c1fd24391c47a81c85cbb77
```

先在已激活的 v0.35 环境复跑 ND 探针和三档 smoke。后者为整模对照，记录现有路径及每档实际执行的层数。

```sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND --check-only \
  --heads 16 --kv-heads 4 --head-size 256 \
  --block-size 128 --batch-sizes 1 --contexts 512
pytest -q tests/ut/attention/test_paged_c8.py tests/ut/attention/test_mixed_kv.py
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log rsi-baseline-three-way.log
```

## 首轮搜索与决策

| 顺序 | 候选及比较 | 晋级依据 |
| --- | --- | --- |
| 1. 只读 A/B | 扩展 `benchmarks/paged_c8_decode.py`，增加显式 ND 只读计时入口。两个实现都预填页，复用同一 query、block table、context 和 K/V 内容。保留生产 BF16 ND/TND 对照，可另跑同 BNSD query 布局的 BF16 诊断来分辨 dispatch 成本。 | 先跑 128-token 页的 c1/512，再跑 c4/2048 与 c16/4096。多请求首跑先验证 scale 广播与不同请求长度。每组先过同量化值相对 L2 ≤ 3% 及逐元素 BF16/稠密 FP32 校验，再记录隔次换序的 event 与 wall 延迟。 |
| 2. ND 写入与 decode | 优先试设备侧 INT8 ND scatter，并与 CPU 预填的 slot 参考比对。写入瓶颈明确时，再考虑合并 K/V quantization 或复用工作缓冲区。单列量化、写入、只读和完整 decode step，对 BF16 使用等量的请求与更新。 | 覆盖逆序页、非整页尾、跨页、最后 token 和 c>1；先确认实际 INT8 页与读回数值。完整 step 的测量包含每 token 的实际工作，CPU 预填只用于校验和只读实验。 |
| 3. 混批接入 | 只有写读数据正确且相关负载显示可复现收益后，再用独立开关接入已有 MixKV 分派。若服务仍分配 640-token 物理页，可先验证 `640 → 5 × 128` 的逻辑页映射，检查跨物理页顺序、写入 slot、尾块、回收及 K/V 偏移，复验 GDN 分组。 | trace 证实 BF16、INT8、INT4 请求在同一实例、同一 decode forward 执行各自精度，记录实际 dtype、页字节与回退次数。原生 INT8 路径命中以 trace 及实测页占用为准。 |

先记录基线波动，再决定是否扩大实验。建议以 c4/2048 或 c16/4096 的只读 event 中位延迟下降 ≥10% 且超出复跑波动作为进入写入优化的信号。若只读优势被写入抵消，沿着量化与 scatter 热点迭代。若目标负载的只读路径没有优势，保留兼容性结论与原始数据，停止 640 页和整模改造，下一轮再用性能画像判断固定页路径是否值得优化。640 物理页直接传 FIA 在现有环境会超过 512-token 页限制。[页大小与形状实测](2026-12-28_mixkv-native-paged-int8-910B.md)

## Co-RSI 执行方式

用 ModelArts 上已可用的 Agent 和 Co-RSI 版本。参考 `workspace_quickstart` 的 workspace target 与 `local_command` benchmark 模板，把已验证的 NPU 回放包装成可重复的 benchmark；模型端点与凭据走现有环境配置。先验证候选目录能被测试进程实际导入，再执行 `corsi doctor`、`corsi plan`、`corsi evaluate`，基线跑通后再用 `corsi run` 搜索，用 `corsi report` 和冻结候选独立复测。具体 recipe 按已安装版本的 schema 生成。[Workspace recipe](https://github.com/openJiuwen-ai/co-rsi/blob/develop/examples/workspace_quickstart/recipe.yaml) · [基线与冻结候选复测](https://github.com/openJiuwen-ai/co-rsi/blob/develop/docs/en/how-to/operations/evaluate-candidates.md)

- 首轮建议最多 3 个候选，每次只验证一个性能假设。先允许改 Ascend 的探针和分页算子入口；写入或调度范围随已验证的瓶颈逐步扩展。评测脚本、数据、评分阈值和最终留出配置由 Agent 在启动前冻结，并放在候选目录之外。
- 候选依次过导入与运行、数值、实际 KV 精度、性能四道检查。基准将各阶段分开记录，数值失败、请求错误或退回 BF16 的轮次保留证据。通过者按同阶段的对照比值排序，同卡复跑至少 3 次，交错 A/B 顺序，回传逐轮样本、中位数和范围。
- c1/512 用于兼容性，c4/2048 用于迭代。保留不同 seed 的 c16/4096 和跨页边界组合给最终复验。若整模候选进入服务测试，`burst-schedule` c4 用于快速回归，`mixed-3way` c4/c16 及 28 道无沙箱质量题用于冻结候选的最终验收。当前可用数据用于回归验证，正式留出评测在扩充独立任务后再做。

## 整模条件与回传

整模只在阶段 3 的真实混批路径可用后评估。锁定权重、tokenizer、prompt、解码参数、请求到达顺序、输出上限、NPU 内存预算及同一张卡。服务沿用 `--dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling --no-enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.5`。质量与 trace 独立运行，计时关闭 trace 和逐位校验。

1. 同一构建跑全 BF16 和当前三档 MixKV 路径，再跑候选三档路径。QDQ 可额外标注为 BF16 物理页的性能对照。使用 `run_mixed_bench.py` 和 `run_batch_sweep.py`，记录 c4/c16 的输出 tok/s、TTFT/TPOT p50/p95、完成数、错误数、实际页容量和精度覆盖率。[引擎 runner 与参数](../../dataset/mixkv-perf/README.md)
2. 用现有离线 runner 和可用的 Pi Harness 比较同轮基线。分别记录完成数、成功数和逐题差异。原有验证样本需要保持完成率和成功率，核查异常重复与集中退化。历史 21/28、23/28 作为参照，验收使用当前同卡复跑的基线。[无沙箱质量 runner](../../dataset/harness/README.md)
3. 报告分开给出相对既有混批路径与全 BF16 的吞吐比例，达到 `1.0×` 才记作追平。显著收益须超出复跑波动，并同时披露 TTFT/TPOT 的尾延迟、实际 INT8 页占用和回退率。若这一轮只到单层，交付可重复的单层结果与下一处瓶颈。

在 GitHub 发布结果时，给出两个仓库的起始与最终 SHA、已有分支的链接、改动摘要、复跑命令、启用和回退方式。候选都只改 Ascend 时，vLLM 仍报告 `08bdd90`。将 `run-manifest.json`、原始指标、Co-RSI 报告和脱敏 trace 或日志引用一起回传到同一 MixPrecision PR，写明各阶段通过情况和最优候选。发布前核对结果能从给出的 SHA 复现。
