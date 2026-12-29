# MixKV 固定页合并写入与读取 910B 测试（Qwen3.5-4B，2026-12-29）

日期：2026-12-29。对象：[PR #31](https://github.com/wei0py/MixPrecision/pull/31) 的固定页三档合并写入与读取候选。引擎为 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) + [vLLM-Ascend `339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5)（分支 `mixkv/v0.35.0rc1-probe-paged-int8-nd`）。模型 Qwen3.5-4B，Ascend 910B 单卡，`TP=PP=DP=1`。

**当前结论：数值门槛未通过。** CPU 用例与算子 `cache_bytes` 通过；三档 smoke 在 `fuse_decode_kv_write=true` 的逐位写入校验处报错，定位为 int8 scale 有 1 ULP 差异。关闭合并写入的基线 smoke 通过。同轮质量对照与基线一致；`burst-schedule` c4 输出吞吐从 25.56 升到 48.26 tok/s（约 1.89×）。B 臂 `mixed-3way` c4/c16 八组全部 63/63，mixed 为同轮 BF16 的 77.2% / 27.2%；A 臂该扫描未跑。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡 |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | 0.35.0，`08bdd90`（`mixkv/v0.35.0-int4`） |
| vLLM-Ascend | `339544b`（`mixkv/v0.35.0rc1-probe-paged-int8-nd`） |
| 服务公共参数 | `--dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling --no-enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --gpu-memory-utilization 0.5 --max-num-seqs 16` |
| 服务 MixKV 参数 | `enabled=true`，`packed_pages=false`，`optimize_decode=true`，`fuse_decode_kv=true`，`verify_fused_decode_kv=false`，`trace=false`；A/B 仅切 `fuse_decode_kv_write` |

## 1. 数值门槛

| 检查 | 结果 |
| --- | --- |
| `tests/ut/attention/test_mixed_kv.py` | 23 passed |
| `test_mixed_kv_decode.py -k cache_bytes` | 4 passed |
| `mixed_kv_smoke.py --mode int4 --optimize-decode --fuse-decode-kv`（A，`fuse_decode_kv_write=false`） | 通过。纯 decode forward 4–16 满足三档各 8 层、`fia_calls=8`、`fused_kv_layers=8`、`verified_fused_kv_layers=8`、`fused_kv_write_layers=0` |
| `mixed_kv_smoke.py --mode int4 --optimize-decode --fuse-decode-kv --fuse-decode-kv-write`（B，`fuse_decode_kv_write=true`） | **失败**。`RuntimeError: Fused MixKV V write differs from the reference before FIA (int8).` |

失败发生在第一个 int8 请求的写入校验。临时诊断输出显示：

- 写入的 V scale 为 `0.11761811375617981`，参考值为 `0.11761810630559921`；FP32 原始位相差 1（`1039196612` 对 `1039196611`）。
- 对应元素码值 63，参考为 64。
- 差异来源是新增 `_append_current` 的 `_quantize_row` 使用 `tl.div_rn(max_abs, 127)` 计算 scale，而参考路径 `_quantize` 使用 PyTorch `amax / 127`；两者在 int8 上可能出现 1 ULP 舍入差异。int4 未触发，K 本次未触发。
- 逐位校验要求码值与 scale 完全一致，因此 smoke 在进入 FIA 前中止。该失败不是编译错误或形状错误。需要上游统一两侧的 scale/码值计算，或明确放宽该逐位门槛。

## 2. 质量门槛（同轮 A/B）

同一模型与顺序，`verify_fused_decode_kv=false`、`trace=false`。四套无沙箱数据合计 28 题。

| 入口 | `fuse_decode_kv_write` | 完成 | 成功 | RULER | LongBench | BFCL | τ² Retail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 离线客户端 | false（A） | 28/28 | 21/28 | 6/6 | 6/6 | 5/8 | 4/8 |
| 离线客户端 | true（B） | 28/28 | 21/28 | 6/6 | 6/6 | 5/8 | 4/8 |
| Pi harness | false（A） | 28/28 | 22/28 | 6/6 | 6/6 | 4/8 | 6/8 |
| Pi harness | true（B） | 28/28 | 22/28 | 6/6 | 6/6 | 4/8 | 6/8 |

按任务 ID 比较 A/B 的完成、成功与输出：

- 离线 28 题 0 处差异。
- Pi 28 题有 1 处输出差异，任务 `tau2-retail-offline-modify-address`，A/B 均完成且均评分失败；其余完成、成功与输出一致。
- 本轮 Pi 的 A/B 成功数均为 22/28，未复现历史记录的 23/28；同轮两臂一致，属于本轮运行结果。

## 3. 吞吐

### `burst-schedule` c4 A/B

同一 `burst-schedule.jsonl`（BF16/INT8 各 32 条）、`--schedule --concurrency 4`、关闭 trace 与逐位校验，同卡串行。两轮均 64/64 成功，0 失败。

| `fuse_decode_kv_write` | 输出 tok/s | 相对 A | TPOT p50 / p95 | TTFT p50 / p95 | wall |
| --- | ---: | ---: | --- | --- | ---: |
| false（A） | 25.56 | 100.0% | 153.8 ms / 155.4 ms | 335.9 ms / 346.0 ms | 160.2 s |
| true（B） | 48.26 | 188.8% | 78.2 ms / 82.2 ms | 342.3 ms / 407.9 ms | 84.9 s |

B 的输出吞吐约为 A 的 **1.89×**，TPOT p50 从 153.8 ms 降到 78.2 ms；TTFT p95 略升至 407.9 ms。

### `mixed-3way` c4/c16（B 臂）

服务配置 `fuse_decode_kv_write=true`、`optimize_decode=true`，`mixed-3way.jsonl` 全 63 条，`bf16/int8/int4/mixed` 与并发 c4 / c16 共 8 组，全部 63/63 成功，0 失败。

| 模式 | c4 tok/s | 相对 BF16 | c4 TPOT p50 / p95 | c4 TTFT p95 | c16 tok/s | 相对 BF16 | c16 TPOT p50 / p95 | c16 TTFT p95 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| bf16 | 51.88 | 100.0% | 74.8 / 75.8 ms | 223.7 ms | 199.27 | 100.0% | 77.6 / 78.2 ms | 413.3 ms |
| int8 | 47.96 | 92.4% | 80.0 / 81.4 ms | 409.9 ms | 85.35 | 42.8% | 184.2 / 184.9 ms | 792.2 ms |
| int4 | 26.18 | 50.5% | 150.2 / 150.9 ms | 415.6 ms | 32.08 | 16.1% | 497.4 / 498.2 ms | 818.3 ms |
| mixed | 40.04 | 77.2% | 90.9 / 109.5 ms | 584.7 ms | 54.26 | 27.2% | 283.3 / 304.6 ms | 1066.7 ms |

B 臂 mixed c4 为 40.04 tok/s，较 [融合读取修复报告](2026-12-28_mixkv-verified-fused-gather-910B.md) 同模式的 15.22 tok/s 明显提高；mixed c16 为 54.26 tok/s，与旧候选的 54.86 tok/s 接近。A 臂 `mixed-3way` 未在本轮运行，因此这里只给出 B 相对同轮 BF16 的比值，不给出相对 A 的比值。

## 结论

1. **数值门槛未通过。** `cache_bytes` 算子用例与 A 臂 smoke 通过；B 臂 smoke 因 int8 写入 scale 1 ULP 差异被逐位校验拦截。该差异需先统一或由上游确认口径。
2. **同轮质量与 A 一致。** 离线均为 28/28 完成、21/28 成功，Pi 均为 28/28 完成、22/28 成功；离线逐题输出 0 差异，Pi 仅 1 题输出差异且两臂均失败。
3. **`burst-schedule` c4 收益明显。** A→B 输出吞吐 25.56→48.26 tok/s（约 1.89×），TPOT p50 降低约 49%。
4. **B 臂三档扫描完成。** `mixed-3way` c4/c16 八组均 63/63，mixed 为同轮 BF16 的 77.2% / 27.2%；A 臂 `mixed-3way` 未跑。
5. **尚待完成。** 严格数值门槛修复后的复跑、A 臂 `mixed-3way`、27B、packed 容量与干净 kernel 编译未完成；本报告不是验收通过。

## 复测命令

```sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# 数值门槛（在 vLLM-Ascend checkout）
pytest -q tests/ut/attention/test_mixed_kv.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --fuse-decode-kv-write --log fused-append-smoke.log

# 质量门槛（在 MixPrecision checkout）
for suite in ruler-niah longbench-offline bfcl-offline tau2-retail-offline; do
  python dataset/harness/run_offline_eval.py \
    --dataset "dataset/harness/${suite}.jsonl" --base-url http://127.0.0.1:8000 \
    --model qwen35-4b --concurrency 3 --send-precision \
    --output "offline-${suite}.json"
done
# Pi harness 经 kv_precision_proxy.py 接到同一服务后运行 run_pi_harness.py

# 吞吐 A/B 与 B 臂三档扫描
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --base-url http://127.0.0.1:8000 --model qwen35-4b --send-precision \
  --output "burst-fused-append-${TAG}.json"
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --batch-sizes 4,16 \
  --base-url http://127.0.0.1:8000 --model qwen35-4b --send-precision \
  --modes bf16,int8,int4,mixed --output "sweep-fused-append-${TAG}.json"
```
