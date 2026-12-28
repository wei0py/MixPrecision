# MixKV 原生分页 INT8 单层 A/B 910B 实测（2026-12-28）

日期：2026-12-28。对象：[原生分页 INT8 单层 A/B](2026-12-28_mixkv-native-paged-int8.md)。引擎为 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) + [vLLM-Ascend `5390003`](https://github.com/wei0py/vllm-ascend/commit/5390003e7a6b5b3a39cb70d448ea54a2213b02a0)（分支 `mixkv/v0.35.0rc1-native-paged-int8`）。Ascend 910B 单卡。默认探针形状为 16 个 Q heads、4 个 KV heads、head size 256，与 Qwen3.5-4B full attention 一致。

本报告记录 PR #26 待测项的 910B 结果。**默认形状下原生 INT8 页兼容性未通过，不能进入默认可计时验收。** `5390003` 的三档版本切换 smoke 通过。Harness 与整模 A/B 未重跑。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡 |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | 0.35.0，`08bdd90`（`mixkv/v0.35.0-int4`） |
| vLLM-Ascend | `5390003`（`mixkv/v0.35.0rc1-native-paged-int8`） |
| 探针 | `benchmarks/paged_c8_decode.py` |
| 默认形状 | `--heads 16 --kv-heads 4 --head-size 256` |

## 1. 默认形状兼容性

按候选文档命令分别跑 128 与 640-token 页，并发 1/4/16、上下文 512/2048/4096，共 18 组。脚本在首个 FIA 调用失败后中止，因此又按组单独复跑，确认每一组的拒绝原因相同。同卡复跑 4096 上下文，结论不变。

| 页大小 | 组数 | 结果 | CANN 报错 |
| --- | ---: | --- | --- |
| 128 | 9 | 全部失败 | `Invalid_Argument(EZ0026): Parameter headDim of FusedInferAttentionScore has incorrect value 256. Reason: IFA GQA with KV NZ only support 128.` |
| 640 | 9 | 全部失败 | `Invalid_Argument(EZ0026): Parameter blockSize of FusedInferAttentionScore has incorrect value 640. Reason: When Page Attention is enabled, blockSize can not be larger than 512.` |

128 页在默认 head size 256 上被 CANN 拒绝，数值对照和计时都没有开始。640 页先被页大小上限拒绝；把 `--head-size` 改成 128 后，640 仍因 `blockSize > 512` 失败。同一诊断下，512-token 页可以通过。当前 FIA 不能直接使用 hybrid attention 的 640 物理页。

完整报错要点：

```text
RuntimeError: npu_fused_infer_attention_score_symint:... call aclnnFusedInferAttentionScoreV3 failed, error code is 561103
Invalid_Argument(EZ0026): Parameter headDim of FusedInferAttentionScore has incorrect value 256. Reason: IFA GQA with KV NZ only support 128.
Failed to execute tiling.
Kernel GetWorkspace failed. opType: 15
FusedInferAttentionScore LaunchAicore failed.
```

```text
RuntimeError: npu_fused_infer_attention_score_symint:... call aclnnFusedInferAttentionScoreV3 failed, error code is 561103
Invalid_Argument(EZ0026): Parameter blockSize of FusedInferAttentionScore has incorrect value 640. Reason: When Page Attention is enabled, blockSize can not be larger than 512.
Failed to execute tiling.
Kernel GetWorkspace failed. opType: 15
FusedInferAttentionScore LaunchAicore failed.
```

## 2. 默认形状数值与单层收益

默认形状在计时前失败，因此没有 128/640 页的同量化值数值、页字节数、`attention_only` 或 `decode_step` 验收数据。

## 3. 诊断：CANN 允许的 head size 128

为确认 INT8 NZ 路径本身能否运行，额外用 `--block-size 128 --head-size 128` 跑了同样九组。这组**不是** Qwen3.5-4B 的 256 维验收，只说明 128 维时探针可以完成数值对照和计时。

九组都通过同量化值 BF16 对照：逐元素在脚本容差内，最坏请求相对 L2 为 0.0034–0.0039，低于 3%；首末请求通过稠密 FP32 参考抽查。INT8 页字节数是 BF16 的一半，静态 scale 固定 2048 B。

| 并发 | 上下文 | BF16 页字节 | INT8 页字节 | scale 字节 | 最坏相对 L2 | attention `event_speedup` | decode-step `event_speedup` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 1048576 | 524288 | 2048 | 0.00384 | 0.844 | 0.411 |
| 1 | 2048 | 4194304 | 2097152 | 2048 | 0.00340 | 0.850 | 0.425 |
| 1 | 4096 | 8388608 | 4194304 | 2048 | 0.00379 | 0.847 | 0.423 |
| 4 | 512 | 4194304 | 2097152 | 2048 | 0.00370 | 0.860 | 0.428 |
| 4 | 2048 | 16777216 | 8388608 | 2048 | 0.00383 | 0.863 | 0.429 |
| 4 | 4096 | 33554432 | 16777216 | 2048 | 0.00386 | 0.853 | 0.423 |
| 16 | 512 | 16777216 | 8388608 | 2048 | 0.00387 | 0.928 | 0.444 |
| 16 | 2048 | 67108864 | 33554432 | 2048 | 0.00387 | 0.926 | 0.445 |
| 16 | 4096 | 134217728 | 67108864 | 2048 | 0.00388 | 1.843 | 0.442 |

同卡复跑 4096：并发 1/4 的 `attention_only` `event_speedup` 仍约 0.85；并发 16 为 2.079。三组 `decode_step` `event_speedup` 分别为 0.428、0.432、0.448。含量化写入后，读取收益没有覆盖写入。

## 4. 版本切换 smoke

`5390003` 仍保留 `e02037f` 的三档混批路径。按候选文档补了一次版本切换 smoke：

| 检查 | 结果 |
| --- | --- |
| `test_mixed_kv_decode.py -k cache_bytes` | `2 passed` |
| `tests/ut/attention/test_mixed_kv.py` | `19 passed` |
| `mixed_kv_smoke.py --mode int4 --optimize-decode --fuse-decode-kv` | 通过 |

纯 decode forward 4–16 均满足：

- `executed_formats` 覆盖 `bf16` / `int8` / `int4`，每档 8 个 attention 层
- `fia_calls=8`
- `fused_kv_layers=8`
- `verified_fused_kv_layers=8`
- `converted_layers=0`

smoke 无差异，原生分页 INT8 也还没有接到调度，因此没有重跑 Harness 和整模 A/B。

## 结论

1. **默认形状的原生 INT8 单层 A/B 未通过兼容性门槛。** Qwen3.5-4B 的 head size 256 被当前 CANN 的 IFA GQA + KV NZ 路径拒绝；640 物理页超过 FIA 页大小上限 512。
2. **128 维诊断可以跑通数值对照，但不能替代默认形状验收。** 该诊断里 INT8 页占用减半；多数组只读 attention 仍慢于 BF16，含量化写入的 decode step 全面更慢。
3. **`5390003` 版本切换 smoke 通过。** 三档同 forward 的 `fia_calls=8`、`verified_fused_kv_layers=8`。整模质量与吞吐仍以 `e02037f` 的既有结果为参考。

## 复测命令

```sh
python benchmarks/paged_c8_decode.py \
  --device 0 --block-size 128 --batch-sizes 1 4 16 --contexts 512 2048 4096 \
  > native-c8-128.jsonl
python benchmarks/paged_c8_decode.py \
  --device 0 --block-size 640 --batch-sizes 1 4 16 --contexts 512 2048 4096 \
  > native-c8-640.jsonl

export VLLM_WORKER_MULTIPROC_METHOD=spawn
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
pytest -q tests/ut/attention/test_mixed_kv.py
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log native-int8-5390003-smoke.log
```

## 在 910B 验证 INT8 ND 分页读取

首轮 vLLM-Ascend [`0bf5523`](https://github.com/wei0py/vllm-ascend/commit/0bf5523e8b8b21e6bbffacc9a27a88e5a3b8bccc) 在 910B4 单卡、CANN `9.3.0.P253`、torch `2.13.0+cpu`、TorchNPU `2.13.0.post1` 和 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) 上运行。首次 FIA 调用以 `561103 / EZ0010` 失败，进程退出码为 1，同卡复跑一致。ND 的 per-channel K/V scale 是 `[4, 1, 256]`，报错列出的形状为 `[1, 4, 1, 256]`、`[1, 4, 256]` 或 `[1, 1024]`。数值对照未开始。当时还不能判定 256 维 ND 读取是否可用；后续 `c983223` 复测见下方。[首轮结果](https://github.com/wei0py/MixPrecision/pull/29#issuecomment-8149284972)

同一 Ascend 分支的 [`c983223`](https://github.com/wei0py/vllm-ascend/commit/c983223dbd41afa25c1fd24391c47a81c85cbb77) 将 ND 的 K/V scale 调整为 `[1, 4, 1, 256]`。复测沿用上面的环境和 vLLM `08bdd90`，只跑首轮的 1 组。使用 Qwen3.5-4B 的 16 个 Q heads、4 个 KV heads、head size 256，页大小 128 tokens，并发 1，上下文 512。探针在 CPU 按逆序 block table 预填真实 INT8 ND 页，随后传给 FIA，继续使用 BNSD query 和静态 per-channel scale。BF16 对照使用同一批 INT8 codes 和 scales 还原的 K/V。

激活原 910B venv，在服务器已有的 vLLM-Ascend checkout 中增量更新并运行探针。

```sh
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-probe-paged-int8-nd
git switch --detach c983223dbd41afa25c1fd24391c47a81c85cbb77
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paged_c8_decode.py \
  --device 0 --int8-kv-layout ND --check-only \
  --heads 16 --kv-heads 4 --head-size 256 \
  --block-size 128 --batch-sizes 1 --contexts 512 > paged-int8-nd-910b.log 2>&1
```

- **通过条件**为进程退出码为 0，日志包含 `"int8_kv_layout": "ND"` 和 `"check_only": true` 的结果。与同量化值 BF16 对照的最坏请求相对 L2 ≤ 3%，同时通过逐元素 BF16 与稠密 FP32 校验（`rtol=0.04, atol=0.02`）。仅 K/V 页的字节数预期为 INT8 1,048,576、BF16 2,097,152；JSON 另列 scale 字节数。请回传完整结果 JSON。
- **失败时**请回传完整 `paged-int8-nd-910b.log`，包括异常栈和 CANN 错误码，并附 `npu-smi info`、CANN、torch / TorchNPU 版本及两个仓库的 SHA。

### 复测结果

`c983223` 在同卡上两次运行均成功退出并得到相同 JSON。**910B4 / CANN 9.3.0.P253 已通过这一组 16/4/256、128-token 页、并发 1、上下文 512 的单层 INT8 ND 读入和数值验收。** [复测原始结果](https://github.com/wei0py/MixPrecision/pull/29#issuecomment-8149411768)

| 指标 | 结果 |
| --- | ---: |
| 与同量化值 BF16 对照的最坏请求相对 L2 | 0.3502%（门槛 3%） |
| 与同量化值 BF16 对照的最大绝对误差 | 0.001953125 |
| 与原始 BF16 输入对照的相对 L2 | 1.5896% |
| 逐元素 BF16 与稠密 FP32 对照 | 通过 |
| INT8 / BF16 K/V 页字节数 | 1,048,576 / 2,097,152 |
| INT8 K/V scale 字节数 | 4,096 |

两次运行的原始 JSON 相同：

```json
{"batch_size": 1, "context": 512, "lengths": [512], "block_size": 128, "num_heads": 16, "num_kv_heads": 4, "head_size": 256, "int8_kv_layout": "ND", "check_only": true, "accuracy": {"max_abs_vs_bf16_with_same_quantized_values": 0.001953125, "worst_request_relative_l2_vs_bf16_with_same_quantized_values": 0.0035021330695599318, "relative_l2_vs_original_bf16": 0.015895997799341734}, "memory": {"bf16_page_bytes": 2097152, "int8_page_bytes": 1048576, "int8_read_scale_bytes": 4096}}
```

复测环境补充：Python `3.12.13`，vLLM-Ascend `c983223dbd41afa25c1fd24391c47a81c85cbb77`，配套 vLLM `08bdd90`。这一组通过的是单层读入与数值门槛，不是只读 attention 计时、写入成本或整模验收。

下一步在 128-token 页上对比 INT8 ND 与 BF16 的只读 attention，先在相同形状上计时，再扩到更长上下文和更高并发。随后分别测量量化、ND 分页写入和完整 decode step 的开销。640-token 物理页映射、整模吞吐及三档混批待后续验证。
