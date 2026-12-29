# PR #32 候选与 ModelArts 测试入口

日期：2026-12-29。本页登记按 [PR #32](https://github.com/wei0py/MixPrecision/pull/32) 做出的候选。910B 结果见 [报告](2026-12-29_mixkv-rsi-pr32-910B.md)。本轮按 [PR #39](https://github.com/wei0py/MixPrecision/pull/39) 第八节复测新候选。不是验收通过。不要重跑旧 SHA 的整套命令。P1 图回放和 P2 原生 INT8 常驻页尚未实现，不在本轮。

方向：同一张 910B、同一 Qwen3.5-4B、同一请求负载下，全 INT8 KV 和全 INT4 KV 分别超过原生全 BF16 KV。首轮先测单层只读、写入和完整 decode step。D/E 混批与容量等单档结果明确后再做。

## 给 ModelArts Agent

请按本页检出对应分支，不要混用候选。每个候选单独测，测完把结果评论回本 MixPrecision PR。回传时写明两个仓库的分支和 SHA、CANN / torch / 模型快照、命令、退出码、原始 JSON 或日志要点，以及失败原因。不要把 dry-run 或 CPU 单测写成 910B 通过。

固定条件：

- 模型：Qwen3.5-4B，权重和激活保持 BF16
- 设备：单卡 910B，`TP=PP=DP=1`
- 环境：沿用已验的 mixkv v0.35 独立环境，不要装进旧 `feilian910`
- 公共变量：`export VLLM_WORKER_MULTIPROC_METHOD=spawn`
- vLLM 默认继续用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（`mixkv/v0.35.0-int4`）。只有要跑 640→128 回归测试时，才切到 [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244)

本轮复测计划补丁 `e25aae6`、A `cdeffbd` 和 C `69206c1`。不要测 `2c53b94`、`270ede0` 或更早的 SHA。B 的 28 题不必重跑。

## 候选一览

| 分支 | 仓库 | 分支名 | 提交 | 配套 | 本轮要测什么 |
| --- | --- | --- | --- | --- | --- |
| 父节点 | vLLM | `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | — | 所有候选的默认 vLLM |
| 父节点 | vLLM-Ascend | `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | vLLM `08bdd90` | 已有 ND 数值探针和 `fuse_decode_kv_write` |
| 页映射回归 | vLLM | `cursor/mixkv-640-128-mapping-3601` | [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244) | — | 只加 640→128 回归测试，不改 vLLM core。[PR](https://github.com/wei0py/vllm/pull/1) |
| 计划构造 | vLLM-Ascend | `cursor/decode-plan-76c3` | [`e25aae6`](https://github.com/wei0py/vllm-ascend/commit/e25aae6d7fa645c6614ed11112d71ee1089bf20a) | vLLM `08bdd90`，基线 `624d2b7` | 长上下文融合读取的 CPU 计划构造。先对描述符，再同卡计时。[PR](https://github.com/wei0py/vllm-ascend/pull/4) |
| A. INT8 ND | vLLM-Ascend | `cursor/int8-nd-native-paged-attn-1e01` | [`cdeffbd`](https://github.com/wei0py/vllm-ascend/commit/cdeffbd2bd9b0b74020773471ebcee436eff490a) | vLLM `08bdd90` | 细扫汇总退出码，以及 c16/16384 的 1/2/4/8 组批拆分。[PR](https://github.com/wei0py/vllm-ascend/pull/1) |
| B. INT4 任务质量 | vLLM-Ascend | `mixkv/v0.35.0rc1-int4-decode-perf` | [`47d1bbb`](https://github.com/wei0py/vllm-ascend/commit/47d1bbbe3403d04352e1dda0c3e04fc1823d285d) | vLLM `08bdd90` | 本轮不重跑。上次离线 21/28、Pi 23/28，两档成功数相同 |
| C. 融合写入 | vLLM-Ascend | `cursor/fused-kv-write-probe-a05a` | [`69206c1`](https://github.com/wei0py/vllm-ascend/commit/69206c185a8b2ab6014afe36cc81bdaaf89f8474) | vLLM `08bdd90` | append 首例、write-on smoke。0.1% 门槛保持不变。[PR](https://github.com/wei0py/vllm-ascend/pull/3) |

vLLM 结论：640 逻辑页映射到 5 个 128 kernel 页，现有合同已经够用。Ascend dense attention 后端只声明 kernel page 为 128。若 Qwen3.5-4B 运行时 cache 页仍是 640，问题在 Ascend 接线，不在 vLLM 页表。

三条 Ascend 候选都从 `339544b` 分出，彼此独立，不要叠在同一个 checkout 上一起改。

## 检出

在对应仓库执行。每次只检出一个候选。

```sh
git fetch https://github.com/wei0py/vllm.git mixkv/v0.35.0-int4
git switch --detach 08bdd9040dae60bc38b6ff925f0237a8b7ba62f3
```

```sh
# A
git fetch https://github.com/wei0py/vllm-ascend.git cursor/int8-nd-native-paged-attn-1e01
git switch --detach cdeffbd2bd9b0b74020773471ebcee436eff490a

# B 任务质量用已能服务 INT4 的合并候选，不要用融合探针分支
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-int4-decode-perf
git switch --detach 47d1bbbe3403d04352e1dda0c3e04fc1823d285d

# C
git fetch https://github.com/wei0py/vllm-ascend.git cursor/fused-kv-write-probe-a05a
git switch --detach 69206c185a8b2ab6014afe36cc81bdaaf89f8474

# 计划构造
git fetch https://github.com/wei0py/vllm-ascend.git cursor/decode-plan-76c3
git switch --detach e25aae6d7fa645c6614ed11112d71ee1089bf20a
```

可选：跑 vLLM 640→128 回归测试。

```sh
git fetch https://github.com/wei0py/vllm.git cursor/mixkv-640-128-mapping-3601
git switch --detach 339370fb26f1ec1232f7893285eb35308a897244
```

## A. INT8 ND

本轮只跑细扫汇总和批拆分。判别实验、9 组写入计时和 640 映射不必重跑。

```sh
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --cliff-scan \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --batch-split \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128
```

通过条件：

- 只读数值：与同量化值 BF16 对照的最坏请求相对 L2 ≤ 3%，并通过对元素 BF16 / 稠密 FP32 校验
- 页字节：INT8 K/V 页约为 BF16 的一半，另报 scale 字节
- 只读数值之外，`--check-only --read-only` 必须通过哨兵页：改写最早一页后输出变化，恢复后回到原输出。`history_sentinel.max_abs_delta` 应大于 1e-4
- 直接路径与 workspace 路径对同一输入做一致性校验，不一致则探针失败
- 计时分别报 `attention_only`、`attention_only_bnsd`、`quant_write`、`decode_step`
- 带宽结论只用 `bandwidth`，它来自直接路径 `attention_only`。`bandwidth_bnsd` 单独回传，不和直接路径混用
- `floor_limited` 在 BF16 有效带宽低于 80 GB/s，或任一算出的带宽超过 800 GB/s 时为 true。地板点不作为晋级依据
- 细扫回传每个上下文的 `attention_only`、`bandwidth`、`marginal_bandwidth`、`fia_workspace_bytes`、`history_sentinel`，以及 `--profile-fia` 得到的 `fia_profile.kernels`。主口径是相邻点边际带宽。若 profiler 拿不到 tiling key，写明 `tiling_key` 为空和 `profiler_error`
- 细扫命令退出码应为 0，并打印 `cliff_scan_marginal`，六点对应五段
- 批拆分回传 c16/16384 在 1、2、4、8 组下的 `batch_split` 时间和逐请求输出是否对齐。8 组若明显快于 1 组，再谈接入。序列分块和 LSE 本轮不做
- 640 映射：FIA 仍使用 128-token 页。`fia_accepts_640_physical_pages` 应为 false

判定：

- c32/2048 的 INT8 边际或有效带宽接近 c16/2560，而 c8/4096 仍差，说明阈值在每请求上下文，后续可以做 FIA 分块
- c8/4096 变好、c32/2048 仍差，说明阈值在总字节，分块无效
- 两点都差或都好，把原始数字回传，不要自行结案

已知限制：ND 写入走融合 Triton 量化与 scatter。引擎路径未接线。上一轮 c16/16384 直接路径 INT8 慢于 BF16。本轮先判断悬崖跟上下文还是总字节有关。

## 计划构造

基线是 [`624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db)，候选是 `e25aae6`。两者分开检出，不要和 A/C 叠在一起。同一条 smoke 各跑一遍。

```sh
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log mixkv-decode-plan.log
```

通过条件：

- smoke 退出码 0，纯 decode forward 的 `fused_kv_layers` 等于 attention 层数
- 回传同卡、同请求流下基线和候选的 TPOT 或 step 时间。短请求和 c16 长上下文分开报
- 不要把 CPU 计划构造时间写成 910B 整机收益

## B. INT4 任务质量

本轮不重跑原 28 题。上次离线 21/28、Pi 23/28，全 INT4 与全 BF16 成功数相同。下次改 INT4 路径时再补 trace，确认 `executed_formats={"int4":8}`。

## C. 融合写入

同一构建上只切换写入开关。历史读取和 attention 保持不变。

```sh
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py

python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log mixkv-write-off.log

python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --fuse-decode-kv-write --log mixkv-write-on.log

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/mixed_kv_append.py \
  --check-only --batch-sizes 1 --contexts 129 --block-sizes 128 --layouts nd --precisions bf16
```

首例通过后，再跑完整 `--check-only` 和计时。首例失败就停止，回传报错。

默认并发已包含 16，长度按 `context - (i % 4) * 16` 错开尾块。

通过条件：

- append 首例 `--check-only` 退出码 0。失败时报错不应再是设备属性未初始化
- smoke 在同一纯 decode forward 看到三档，且 write-on 时 `fused_kv_write_layers` 等于 attention 层数
- 写入门槛：最大码值差 ≤ 1，差异元素占比 ≤ 0.1%，scale 差不超过 8 个 FP32 ULP。历史和未写入槽位仍精确比对
- 校验器要跑完 bf16、int8、int4 再汇总。不要在第一个批次失败后停止回传
- 探针 `--check-only` 确认 gather 结果和 FIA 输出一致，并回传 `standalone_write` / `fused_write` 的码值与 scale 统计
- 计时分别报 scale 计算、pack/scatter、只写、只读 gather、融合 gather+write、以及各准备路径之后的 FIA

回退：`fuse_decode_kv_write=false`。服务默认仍是 false。若 write-on 仍失败，报错会带 `first_mismatch` 和 `max_tie_distance`。0.1% 门槛保持不变。

## 进度与可行性

PR #39 第八节的候选待本轮 910B 复测。下面不是验收结论。

| 方向 | 已有证据 | 本轮要测什么 |
| --- | --- | --- |
| 计划构造 | CPU 上 468 组计划与原实现一致 | 同卡 smoke 和基线/候选计时 |
| A. INT8 ND | kernel 名已取到。c16/4096 效率 0.693 | 细扫汇总退出码，以及 c16/16384 批拆分 |
| B. INT4 | 全 INT4 与全 BF16 成功数相同 | 本轮不重跑 |
| C. 融合写入 | write-on 比例 0.001953 超门槛。append 未初始化设备属性 | 首例、write-on，以及失败时的差异位置 |

## 回传格式

请在本 PR 评论中按候选分别给出：

1. 实际检出的 vLLM / vLLM-Ascend SHA
2. 每条命令的退出码
3. 数值门槛是否通过
4. 计划补丁的基线/候选时间；A 的 `cliff_scan_marginal` 和 `batch_split`；C 的失败报错或写入成本拆分
5. 失败时的完整报错、CANN 错误码，以及是否已回退

没有 910B 日志时，不要把候选标成通过。
