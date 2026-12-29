# PR #32 候选与 ModelArts 测试入口

日期：2026-12-29。本页登记按 [PR #32](https://github.com/wei0py/MixPrecision/pull/32) 做出的候选。910B 结果见 [报告](2026-12-29_mixkv-rsi-pr32-910B.md)。按 [PR #39](https://github.com/wei0py/MixPrecision/pull/39) 第九节复测的 C `6950d3c` 已回传：INT8 c1/129 通过，write-on 仍失败。不是验收通过。

方向：同一张 910B、同一 Qwen3.5-4B、同一请求负载下，全 INT8 KV 和全 INT4 KV 分别超过原生全 BF16 KV。首轮先测单层只读、写入和完整 decode step。D/E 混批与容量等单档结果明确后再做。

## 给 ModelArts Agent

请按本页检出对应分支，不要混用候选。每个候选单独测，测完把结果评论回本 MixPrecision PR。回传时写明两个仓库的分支和 SHA、CANN / torch / 模型快照、命令、退出码、原始 JSON 或日志要点，以及失败原因。不要把 dry-run 或 CPU 单测写成 910B 通过。

固定条件：

- 模型：Qwen3.5-4B，权重和激活保持 BF16
- 设备：单卡 910B，`TP=PP=DP=1`
- 环境：沿用已验的 mixkv v0.35 独立环境，不要装进旧 `feilian910`
- 公共变量：`export VLLM_WORKER_MULTIPROC_METHOD=spawn`
- vLLM 默认继续用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)（`mixkv/v0.35.0-int4`）。只有要跑 640→128 回归测试时，才切到 [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244)

第九节回传已到。不要重跑 `e25aae6`、`cdeffbd`、`69206c1`、`6950d3c`。P1 图回放和 P2 原生 INT8 直读尚未实现。

## 候选一览

| 分支 | 仓库 | 分支名 | 提交 | 配套 | 本轮要测什么 |
| --- | --- | --- | --- | --- | --- |
| 父节点 | vLLM | `mixkv/v0.35.0-int4` | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) | — | 所有候选的默认 vLLM |
| 父节点 | vLLM-Ascend | `mixkv/v0.35.0rc1-probe-paged-int8-nd` | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) | vLLM `08bdd90` | 已有 ND 数值探针和 `fuse_decode_kv_write` |
| 页映射回归 | vLLM | `cursor/mixkv-640-128-mapping-3601` | [`339370f`](https://github.com/wei0py/vllm/commit/339370fb26f1ec1232f7893285eb35308a897244) | — | 只加 640→128 回归测试，不改 vLLM core。[PR](https://github.com/wei0py/vllm/pull/1) |
| 计划构造 | vLLM-Ascend | `cursor/decode-plan-76c3` | [`e25aae6`](https://github.com/wei0py/vllm-ascend/commit/e25aae6d7fa645c6614ed11112d71ee1089bf20a) | vLLM `08bdd90`，基线 `624d2b7` | 本轮不重跑。smoke 已通过，整机收益未确认。[PR](https://github.com/wei0py/vllm-ascend/pull/4) |
| A. INT8 ND | vLLM-Ascend | `cursor/int8-nd-native-paged-attn-1e01` | [`cdeffbd`](https://github.com/wei0py/vllm-ascend/commit/cdeffbd2bd9b0b74020773471ebcee436eff490a) | vLLM `08bdd90` | 本轮不重跑。细扫和批拆分已回传。[PR](https://github.com/wei0py/vllm-ascend/pull/1) |
| B. INT4 任务质量 | vLLM-Ascend | `mixkv/v0.35.0rc1-int4-decode-perf` | [`47d1bbb`](https://github.com/wei0py/vllm-ascend/commit/47d1bbbe3403d04352e1dda0c3e04fc1823d285d) | vLLM `08bdd90` | 本轮不重跑。上次离线 21/28、Pi 23/28，两档成功数相同 |
| C. 融合写入 | vLLM-Ascend | `cursor/fused-kv-write-probe-a05a` | [`6950d3c`](https://github.com/wei0py/vllm-ascend/commit/6950d3cbab552d6e42df5f93cadce4c60a710d31) | vLLM `08bdd90` | INT8 c1/129 通过。write-on 仍超 0.1% 门槛。[PR](https://github.com/wei0py/vllm-ascend/pull/3) |
| P1. 图回放 | — | — | — | — | 未实现，本轮不测 |
| P2. INT8 直读 | — | — | — | — | 未实现，本轮不测 |

vLLM 结论：640 逻辑页映射到 5 个 128 kernel 页，现有合同已经够用。Ascend dense attention 后端只声明 kernel page 为 128。若 Qwen3.5-4B 运行时 cache 页仍是 640，问题在 Ascend 接线，不在 vLLM 页表。

三条 Ascend 候选都从 `339544b` 分出，彼此独立，不要叠在同一个 checkout 上一起改。

## 检出

在对应仓库执行。每次只检出一个候选。

```sh
git fetch https://github.com/wei0py/vllm.git mixkv/v0.35.0-int4
git switch --detach 08bdd9040dae60bc38b6ff925f0237a8b7ba62f3
```

```sh
# C. 本轮只检出这一条
git fetch https://github.com/wei0py/vllm-ascend.git cursor/fused-kv-write-probe-a05a
git switch --detach 6950d3cbab552d6e42df5f93cadce4c60a710d31
```

A、计划构造和 B 本轮不检出。

## A. INT8 ND

本轮不重跑。上一轮细扫和批拆分已回传，见 [910B 报告](2026-12-29_mixkv-rsi-pr32-910B.md)。

## 计划构造

本轮不重跑。基线是 [`624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db)，候选是 `e25aae6`。结果见 [910B 报告](2026-12-29_mixkv-rsi-pr32-910B.md)。

## B. INT4 任务质量

本轮不重跑原 28 题。上次离线 21/28、Pi 23/28，全 INT4 与全 BF16 成功数相同。下次改 INT4 路径时再补 trace，确认 `executed_formats={"int4":8}`。

## C. 融合写入

检出 `6950d3c`。先跑原失败的 INT8 单例，再跑 write-on。任一正确性检查失败时暂停完整计时。

```sh
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/mixed_kv_append.py \
  --device 0 --check-only \
  --batch-sizes 1 --contexts 129 --block-sizes 128 --layouts nd --precisions int8

python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --fuse-decode-kv-write --log mixkv-write-on.log
```

通过条件：

- INT8 c1/129 的 `--check-only` 退出码 0。历史和未写入槽位按存储位比较
- 若位比较仍失败，记录首个差异所在的 K/V、页、offset 和原始字节
- write-on 仍用原门槛：最大码值差 ≤ 1，差异元素占比 ≤ 0.1%，scale 差不超过 8 个 FP32 ULP
- 若 write-on 失败，回传完整报错，其中应有 `first_mismatch`、`max_mismatch_distance_to_half` 和 `max_scale_delta`。不要把 `max_mismatch_distance_to_half=0` 单独写成两条路径计算一致
- 两条路径都通过后，再分别核对当前码值、恢复后的 K/V 和 FIA 输出，然后补完整写入成本

回退：`fuse_decode_kv_write=false`。服务默认仍是 false。0.1% 门槛保持不变。

## 进度与可行性

PR #39 第九节只下发 C 的新补丁。下面不是验收结论。

| 方向 | 已有证据 | 本轮要测什么 |
| --- | --- | --- |
| 计划构造 | smoke 通过，输出一致。整机收益未确认 | 本轮不重跑 |
| A. INT8 ND | 细扫退出码 0。批拆分 2 组最快 | 本轮不重跑 |
| B. INT4 | 全 INT4 与全 BF16 成功数相同 | 本轮不重跑 |
| C. 融合写入 | `69206c1` 的 write-on 超比例门槛。完整 append 在 int8 历史比对处失败 | `6950d3c` 的 INT8 c1/129 和 write-on |
| P1 / P2 | 未实现 | 本轮不测 |

## 回传格式

请在本 PR 评论中按候选分别给出：

1. 实际检出的 vLLM / vLLM-Ascend SHA
2. 每条命令的退出码
3. 数值门槛是否通过
4. C 的 INT8 c1/129 退出码、write-on 完整报错或通过后的码值、恢复后 K/V 与 FIA 输出。失败时写明 K/V、页、offset 和原始字节
5. 失败时的完整报错、CANN 错误码，以及是否已回退

没有 910B 日志时，不要把候选标成通过。
