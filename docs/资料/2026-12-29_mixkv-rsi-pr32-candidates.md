# PR #32 候选与 ModelArts 测试入口

日期：2026-12-29。本页登记按 [PR #32](https://github.com/wei0py/MixPrecision/pull/32) 做出的候选。910B 结果见 [报告](2026-12-29_mixkv-rsi-pr32-910B.md)。本轮按 [PR #39](https://github.com/wei0py/MixPrecision/pull/39) 复测 P0、P4、P5 候选。不是验收通过。P1 压 Host gap 和 P2 整模接线不在本轮。

方向：同一张 910B、同一 Qwen3.5-4B、同一请求负载下，全 INT8 KV 和全 INT4 KV 分别超过原生全 BF16 KV。首轮先测单层只读、写入和完整 decode step。D/E 混批与容量等单档结果明确后再做。

## 给 ModelArts Agent

请按本页检出对应分支，不要混用候选。每个候选单独测，测完把结果评论回本 MixPrecision PR。回传时写明两个仓库的分支和 SHA、CANN / torch / 模型快照、命令、退出码、原始 JSON 或日志要点，以及失败原因。不要把 dry-run 或 CPU 单测写成 910B 通过。

固定条件：

- 模型：Qwen3.5-4B，权重和激活保持 BF16
- 设备：单卡 910B，`TP=PP=DP=1`
- 环境：沿用已验的 mixkv v0.35 独立环境，不要装进旧 `feilian910`
- 公共变量：`export VLLM_WORKER_MULTIPROC_METHOD=spawn`
- vLLM 默认继续用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（`mixkv/v0.35.0-int4`）。只有要跑 640→128 回归测试时，才切到 [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244)

本轮复测 A `bb0a511`、B `a5e5790` 和 C `779c18c`。不要测 `fcb1a9c`、`d9f26a3`、`9a0d4b8` 或更早的 SHA。640→128 回归不必重跑。B 的融合速度路径继续冻结。带宽结论只用直接路径，并且只看 `floor_limited=false` 的点。

## 候选一览

| 分支 | 仓库 | 分支名 | 提交 | 配套 | 本轮要测什么 |
| --- | --- | --- | --- | --- | --- |
| 父节点 | vLLM | `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | — | 所有候选的默认 vLLM |
| 父节点 | vLLM-Ascend | `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | vLLM `08bdd90` | 已有 ND 数值探针和 `fuse_decode_kv_write` |
| 页映射回归 | vLLM | `cursor/mixkv-640-128-mapping-3601` | [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244) | — | 只加 640→128 回归测试，不改 vLLM core。[PR](https://github.com/wei0py/vllm/pull/1) |
| A. INT8 ND | vLLM-Ascend | `cursor/int8-nd-native-paged-attn-1e01` | [`bb0a511`](https://github.com/wei0py/vllm-ascend/commit/bb0a5116cabd22d797b959ef3882e40c087cff24) | vLLM `08bdd90` | P0：c16 细扫 1024–4096、哨兵页、直接路径带宽、可选 FIA kernel 名。[PR](https://github.com/wei0py/vllm-ascend/pull/1) |
| B. INT4 | vLLM-Ascend | `cursor/int4-fused-decode-9166` | [`a5e5790`](https://github.com/wei0py/vllm-ascend/commit/a5e5790ef58338c8550ce9b53c0c708504d6939e) | vLLM `08bdd90` | P4：`--check-only` 报 K-only、V-only 和 K 逐通道 / V 逐 token 的 L2。[PR](https://github.com/wei0py/vllm-ascend/pull/2) |
| C. 融合写入 | vLLM-Ascend | `cursor/fused-kv-write-probe-a05a` | [`779c18c`](https://github.com/wei0py/vllm-ascend/commit/779c18cecbbe50994e5d13aa0407125ee929830d) | vLLM `08bdd90` | P5：复测 write-on smoke 和 `mixed_kv_append.py`。[PR](https://github.com/wei0py/vllm-ascend/pull/3) |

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
git switch --detach bb0a5116cabd22d797b959ef3882e40c087cff24

# B
git fetch https://github.com/wei0py/vllm-ascend.git cursor/int4-fused-decode-9166
git switch --detach a5e5790ef58338c8550ce9b53c0c708504d6939e

# C
git fetch https://github.com/wei0py/vllm-ascend.git cursor/fused-kv-write-probe-a05a
git switch --detach 779c18cecbbe50994e5d13aa0407125ee929830d
```

可选：跑 vLLM 640→128 回归测试。

```sh
git fetch https://github.com/wei0py/vllm.git cursor/mixkv-640-128-mapping-3601
git switch --detach 339370fb26f1ec1232f7893285eb35308a897244
```

## A. INT8 ND

先复现原来的只读数值门槛。这一版的 `--check-only` 如果没加 `--read-only`，会连当前 token 写入一起跑。

```sh
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND --check-only --read-only \
  --heads 16 --kv-heads 4 --head-size 256 \
  --block-size 128 --batch-sizes 1 --contexts 512

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND --read-only \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128 \
  --batch-sizes 1 4 16 --contexts 512 2048 4096

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128 \
  --batch-sizes 1 4 16 --contexts 512 2048 4096

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128 \
  --batch-sizes 1 4 16 --contexts 512 2048 4096 \
  --map-logical-block-size 640

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND --read-only \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128 \
  --batch-sizes 16 --contexts 16384

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --cliff-scan --profile-fia \
  --heads 16 --kv-heads 4 --head-size 256 --block-size 128
```

通过条件：

- 只读数值：与同量化值 BF16 对照的最坏请求相对 L2 ≤ 3%，并通过对元素 BF16 / 稠密 FP32 校验
- 页字节：INT8 K/V 页约为 BF16 的一半，另报 scale 字节
- 只读数值之外，`--check-only --read-only` 必须通过哨兵页：改写最早一页后输出变化，恢复后回到原输出。`history_sentinel.max_abs_delta` 应大于 1e-4
- 直接路径与 workspace 路径对同一输入做一致性校验，不一致则探针失败
- 计时分别报 `attention_only`、`attention_only_bnsd`、`quant_write`、`decode_step`
- 带宽结论只用 `bandwidth`，它来自直接路径 `attention_only`。`bandwidth_bnsd` 单独回传，不和直接路径混用
- `floor_limited` 现在按 BF16 有效带宽低于 80 GB/s 判定。地板点不作为晋级依据
- 细扫回传每个上下文的 `attention_only`、`bandwidth`、`fia_workspace_bytes`、`history_sentinel`，以及 `--profile-fia` 得到的 `fia_profile.kernels`。若 profiler 拿不到 tiling key，写明 `tiling_key` 为空和 `profiler_error`
- 640 映射：FIA 仍使用 128-token 页。`fia_accepts_640_physical_pages` 应为 false

已知限制：ND 写入走融合 Triton 量化与 scatter。引擎路径未接线。上一轮 c16/16384 直接路径 INT8 慢于 BF16。本轮先定位 2048 到 4096 的带宽悬崖。

## B. INT4 融合 attention

```sh
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_int4_decode.py --check-only
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_int4_paged_decode.py
```

默认形状：16/4/256，页大小 128，c4/c16 × 2048/4096。本轮不要求重跑融合路径计时。若要留档，可以再跑不带 `--check-only` 的探针，但不要把速度结果写成晋级依据。

通过条件：

- `--check-only` 退出码 0
- 回传 `relative_l2_k_only_vs_bf16`、`relative_l2_v_only_vs_bf16`、`relative_l2_k_channel_v_token_vs_bf16`，以及原来的 per-row 和 group-32 L2
- 这些量化轴还没有写进 MixKV 页布局。目标是看 K 逐通道能否把 L2 降到 5% 附近

已知限制：融合速度路径继续冻结。不要进入整模。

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

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/mixed_kv_append.py --check-only
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/mixed_kv_append.py
```

默认并发已包含 16，长度按 `context - (i % 4) * 16` 错开尾块。

通过条件：

- 算子测试比较完整 cache bytes
- smoke 在同一纯 decode forward 看到三档，且 write-on 时 `fused_kv_write_layers` 等于 attention 层数
- 探针 `--check-only` 确认 reference / standalone / fused 的 cache bytes、gather 结果和 FIA 输出一致
- 计时分别报 scale 计算、pack/scatter、只写、只读 gather、融合 gather+write、以及各准备路径之后的 FIA

回退：`fuse_decode_kv_write=false`。服务默认仍是 false。若 write-on 仍失败，报错会带 `code_mismatch` 和 `scale_mismatch`。

## 进度与可行性

PR #39 的计划待本轮 910B 复测。下面不是验收结论。

| 方向 | 已有证据 | 本轮要测什么 |
| --- | --- | --- |
| A. INT8 ND | 直接路径 c16/2048 为 1.911×，c16/4096 为 1.232×，c16/16384 为 0.935× | 细扫定位 2048 到 4096 的悬崖，并用哨兵页确认 2048 的高带宽不是漏读历史 |
| B. INT4 | group-32 L2 为 13.8%–14.2% | K-only / V-only 归因，以及 K 逐通道、V 逐 token 的 L2 |
| C. 融合写入 | int8 写入已过，int4 仍差 1 个 code 和 2 个 scale | 复测 write-on 和 append 探针，通过后才有写入成本 |

## 回传格式

请在本 PR 评论中按候选分别给出：

1. 实际检出的 vLLM / vLLM-Ascend SHA
2. 每条命令的退出码
3. 数值门槛是否通过
4. A 的细扫时间、直接路径带宽、哨兵页和 kernel 名；B 的 K-only、V-only 和 K 逐通道 L2；C 的失败报错或写入成本拆分
5. 失败时的完整报错、CANN 错误码，以及是否已回退

没有 910B 日志时，不要把候选标成通过。
