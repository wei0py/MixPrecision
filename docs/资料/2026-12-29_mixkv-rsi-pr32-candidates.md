# PR #32 候选与 ModelArts 测试入口

日期：2026-12-29。本页登记按 [PR #32](https://github.com/wei0py/MixPrecision/pull/32) 做出的候选。910B 结果见 [报告](2026-12-29_mixkv-rsi-pr32-910B.md)。本轮复测第三轮 A/B/C。不是验收通过。

方向：同一张 910B、同一 Qwen3.5-4B、同一请求负载下，全 INT8 KV 和全 INT4 KV 分别超过原生全 BF16 KV。首轮先测单层只读、写入和完整 decode step。D/E 混批与容量等单档结果明确后再做。

## 给 ModelArts Agent

请按本页检出对应分支，不要混用候选。每个候选单独测，测完把结果评论回本 MixPrecision PR。回传时写明两个仓库的分支和 SHA、CANN / torch / 模型快照、命令、退出码、原始 JSON 或日志要点，以及失败原因。不要把 dry-run 或 CPU 单测写成 910B 通过。

固定条件：

- 模型：Qwen3.5-4B，权重和激活保持 BF16
- 设备：单卡 910B，`TP=PP=DP=1`
- 环境：沿用已验的 mixkv v0.35 独立环境，不要装进旧 `feilian910`
- 公共变量：`export VLLM_WORKER_MULTIPROC_METHOD=spawn`
- vLLM 默认继续用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（`mixkv/v0.35.0-int4`）。只有要跑 640→128 回归测试时，才切到 [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244)

本轮复测 A `4b9a24c`、B `d1aa41e` 和 C `7d5e626`。第二轮结果已经回传。B 若单层仍远慢于 BF16，不要进入整模。640→128 回归不必重跑。不要测 `1fd00dd`、`230193b` 或 `5582e3f`。

## 候选一览

| 分支 | 仓库 | 分支名 | 提交 | 配套 | 本轮要测什么 |
| --- | --- | --- | --- | --- | --- |
| 父节点 | vLLM | `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | — | 所有候选的默认 vLLM |
| 父节点 | vLLM-Ascend | `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | vLLM `08bdd90` | 已有 ND 数值探针和 `fuse_decode_kv_write` |
| 页映射回归 | vLLM | `cursor/mixkv-640-128-mapping-3601` | [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244) | — | 只加 640→128 回归测试，不改 vLLM core。[PR](https://github.com/wei0py/vllm/pull/1) |
| A. INT8 ND | vLLM-Ascend | `cursor/int8-nd-native-paged-attn-1e01` | [`4b9a24c`](https://github.com/wei0py/vllm-ascend/commit/4b9a24ceda44ae3a10d4dc8f91af7841aad592d7) | vLLM `08bdd90` | 重测只读、写入和完整 step。`230193b` 完整 step 仅 c16/4096 快于 BF16。[PR](https://github.com/wei0py/vllm-ascend/pull/1) |
| B. INT4 融合 attention | vLLM-Ascend | `cursor/int4-fused-decode-9166` | [`d1aa41e`](https://github.com/wei0py/vllm-ascend/commit/d1aa41efa1d68ac37f97b7503a9b3a45142beb00) | vLLM `08bdd90` | 重测数值和三条路径计时。`5582e3f` 融合路径约慢 400–862×。[PR](https://github.com/wei0py/vllm-ascend/pull/2) |
| C. 融合写入 | vLLM-Ascend | `cursor/fused-kv-write-probe-a05a` | [`7d5e626`](https://github.com/wei0py/vllm-ascend/commit/7d5e6269719ec4e18e1d72f833c57f0428ff211b) | vLLM `08bdd90` | 复测 write-on smoke 和 `mixed_kv_append.py`。`28c1016` 仍失败。[PR](https://github.com/wei0py/vllm-ascend/pull/3) |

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
git switch --detach 4b9a24ceda44ae3a10d4dc8f91af7841aad592d7

# B
git fetch https://github.com/wei0py/vllm-ascend.git cursor/int4-fused-decode-9166
git switch --detach d1aa41efa1d68ac37f97b7503a9b3a45142beb00

# C
git fetch https://github.com/wei0py/vllm-ascend.git cursor/fused-kv-write-probe-a05a
git switch --detach 7d5e6269719ec4e18e1d72f833c57f0428ff211b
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
```

通过条件：

- 只读数值：与同量化值 BF16 对照的最坏请求相对 L2 ≤ 3%，并通过对元素 BF16 / 稠密 FP32 校验
- 页字节：INT8 K/V 页约为 BF16 的一半，另报 scale 字节
- 计时：同卡换序，分别报 `attention_only`、`quant_write`、`decode_step` 的 event / wall 时间，以及相对 BF16 的比值
- 640 映射：FIA 仍使用 128-token 页。JSON 里 `fia_accepts_640_physical_pages` 应为 false。不要把 640 物理页直接交给 FIA

已知限制：ND 写入走融合 Triton 量化与 scatter，不是 `npu_scatter_pa_kv_cache`。引擎路径未接线。第二轮写入 speedup 为 0.765–0.801。本轮每个 token 一次量化并 scatter 全部 KV head，要重测 `quant_write` 和 `decode_step`。

## B. INT4 融合 attention

```sh
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_int4_decode.py --check-only
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_int4_decode.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_int4_paged_decode.py
```

默认形状：16/4/256，页大小 128，c4/c16 × 2048/4096。对照三条路径：原生 BF16 FIA、现有 INT4 gather+FIA、新融合路径。

通过条件：

- `--check-only` 退出码 0
- 两条 CPU 参考按 BF16 容差 `rtol=0.02, atol=0.02` 互相对照；融合输出相对 CPU 参考、gather 输出相对同量化值稠密参考，落在探针容差内
- 计时报三条路径的 event / wall 时间，以及相对 BF16 的比值

已知限制：未接引擎，`fuse_int4_decode` 未接线。物理分配仍按 BF16 页大小预留，这次测不出容量收益。本轮用 `tl.dot` 做 QK/PV，并把 GQA 组补到 16 行。若仍远慢于 BF16，不要进入整模。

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

通过条件：

- 算子测试比较完整 cache bytes
- smoke 在同一纯 decode forward 看到三档，且 write-on 时 `fused_kv_write_layers` 等于 attention 层数
- 探针 `--check-only` 确认 reference / standalone / fused 的 cache bytes、gather 结果和 FIA 输出一致
- 计时分别报 scale 计算、pack/scatter、只写、只读 gather、融合 gather+write、以及各准备路径之后的 FIA

回退：`fuse_decode_kv_write=false`。服务默认仍是 false。若 write-on 仍失败，报错会带 `code_mismatch` 和 `scale_mismatch`。

## 进度与可行性

第二轮 910B 已给出方向判断。第三轮候选待复测，下面不是验收结论。

| 方向 | 已有证据 | 可行性 |
| --- | --- | --- |
| A. INT8 ND | 数值通过。只读在 c16/2048 为 1.875×、c16/4096 为 1.183×。写入约 0.77–0.80×。完整 step 仅 c16/4096 为 1.195× | 高并发长上下文有机会超过 BF16。c1/c4 和 c16/512 的只读仍慢于 BF16，单靠再缩写入不够 |
| B. INT4 融合 attention | 数值通过。`5582e3f` 融合路径约慢 400–862×，gather+FIA 约慢 95–188× | 当前 Triton 路径不能进入整模。`d1aa41e` 改用 `tl.dot` 后仍要看 910B。若仍慢一个数量级以上，需要 Cube / AscendC 解包加 FIA，或放弃这条融合路径 |
| C. 融合写入 | 算子和 write-off 通过。`28c1016` 的 write-on 和探针失败。`7d5e626` 含 `1fd00dd` 的舍入和设备修复 | 工程上可行，但还没有 910B 写入成本。先过数值，再谈是否缩短 decode |

## 回传格式

请在本 PR 评论中按候选分别给出：

1. 实际检出的 vLLM / vLLM-Ascend SHA
2. 每条命令的退出码
3. 数值门槛是否通过
4. 相对原生 BF16 的只读、写入、完整 step 时间
5. 失败时的完整报错、CANN 错误码，以及是否已回退

没有 910B 日志时，不要把候选标成通过。
