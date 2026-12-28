# MixKV 固定页融合读取修复 910B 复测（Qwen3.5-4B，2026-12-28）

日期：2026-12-28。对象：MixPrecision `main` 上的 `dataset/mixkv-perf` 与无沙箱 `dataset/harness`。引擎为 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) + [vLLM-Ascend `e02037f`](https://github.com/wei0py/vllm-ascend/commit/e02037f281e78b2bb8f927da1e2624179b5a0382)（分支 `mixkv/v0.35.0rc1-verified-fused-gather`）。模型 Qwen3.5-4B，Ascend 910B 单卡，`TP=PP=DP=1`；质量与吞吐分别用两张卡并行或单卡串行执行。

本报告记录 [融合读取修复候选](2026-12-28_mixkv-verified-fused-gather.md) 的 910B 复测结果，**数值与质量门槛通过，待验收**。27B、packed 容量、需要沙箱的基准和干净 kernel 编译未测。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡 |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | 0.35.0，`08bdd90` |
| vLLM-Ascend | `e02037f`（`mixkv/v0.35.0rc1-verified-fused-gather`） |
| 模型 | Qwen3.5-4B |
| 服务公共参数 | `--dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling --no-enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --gpu-memory-utilization 0.5 --max-num-seqs 16` |
| 服务 MixKV 参数 | `enabled=true`，`packed_pages=false`，`optimize_decode=true`，`trace=false`，`verify_fused_decode_kv=false`（数值 smoke 除外） |

## 1. 数值门槛

| 检查 | 结果 |
| --- | --- |
| `test_mixed_kv_decode.py -k cache_bytes` | `2 passed`（ND/HND、跨页、非零存储偏移、三档格式、尾块和零值） |
| `tests/ut/attention/test_mixed_kv.py` | `19 passed` |
| `mixed_kv_smoke.py --mode int4 --optimize-decode --fuse-decode-kv` | 通过。smoke 内部开启 `verify_fused_decode_kv=true` |

smoke worker trace 中，纯 decode forward 4–16 均满足：

- `executed_formats` 覆盖 `bf16` / `int8` / `int4`，每档 8 个 attention 层
- `fia_calls=8`
- `fused_kv_layers=8`
- `verified_fused_kv_layers=8`（融合收集的 K 和 V 在 FIA 前与参考读取逐位一致）
- `converted_layers=0`

## 2. 质量门槛

同一轮、同一模型上对比 `fuse_decode_kv=true` 与 `false`，均开启 `optimize_decode=true`，关闭 `trace` 与 `verify_fused_decode_kv`。服务按四套无沙箱数据依次运行离线客户端（并发 3）与 Pi harness。

| 入口 | `fuse_decode_kv` | 完成 | 成功 | RULER | LongBench | BFCL | τ² Retail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 离线客户端 | false | 28/28 | 21/28 | 6/6 | 6/6 | 5/8 | 4/8 |
| 离线客户端 | true | 28/28 | 21/28 | 6/6 | 6/6 | 5/8 | 4/8 |
| Pi harness | false | 28/28 | 23/28 | 6/6 | 6/6 | 5/8 | 6/8 |
| Pi harness | true | 28/28 | 23/28 | 6/6 | 6/6 | 5/8 | 6/8 |

按任务 ID 比较 `true` 与 `false` 的 `completed`、`ok` 和输出内容，离线 28 题与 Pi 28 题均 **0 处差异**。历史基线（离线 21/28、Pi 23/28）复现，上一版 `fuse_decode_kv=true` 的重复单字符退化未再出现。

## 3. 吞吐复测

### `burst-schedule` 固定页 A/B

同一 `burst-schedule.jsonl`（BF16/INT8 各 32 条）、`--schedule --concurrency 4`、关闭 trace 与逐位校验，同一张 910B 上串行执行。两轮均 **64/64 成功，0 失败**。

| `fuse_decode_kv` | 输出 tok/s | 相对 false | TPOT p50 / p95 | TTFT p50 / p95 | wall |
| --- | ---: | ---: | --- | --- | ---: |
| false | 20.74 | 100.0% | 189.8 ms / 196.8 ms | 333.0 ms / 415.1 ms | 197.5 s |
| true | 24.95 | 120.3% | 154.2 ms / 204.7 ms | 333.2 ms / 409.5 ms | 164.2 s |

修复后的融合路径输出吞吐为 `false` 的 **120.3%**（约 1.20×），TPOT p50 降低约 18.8%，TTFT p95 相近；TPOT p95 略升至 204.7 ms。相较上一版存在质量回归的融合实现（46.50 tok/s，离线仅 2/28 成功），本候选改用参考写入布局和批量 K/V 量化以保证逐位正确，吞吐收益明显变小。开启融合后仍约为同轮全 BF16（`mixed-3way` c4 50.82 tok/s）的 49%，混批慢于全 BF16。

### 三档补充扫描

服务配置 `fuse_decode_kv=true`、`optimize_decode=true`，`mixed-3way.jsonl` 全 63 条，`bf16/int8/int4/mixed` 与并发 c4 / c16 共 8 组，全部 **63/63 成功，0 失败**。先用每条 6 条请求预热各模式。

| 模式 | c4 tok/s | 相对 BF16 | c4 TPOT p50 / p95 | c4 TTFT p95 | c16 tok/s | 相对 BF16 | c16 TPOT p50 / p95 | c16 TTFT p95 |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| bf16 | 50.82 | 100.0% | 76.6 / 77.5 ms | 218.9 ms | 194.45 | 100.0% | 79.1 / 80.4 ms | 423.7 ms |
| int8 | 30.32 | 59.7% | 127.9 / 128.8 ms | 401.6 ms | 113.56 | 58.4% | 135.5 / 136.2 ms | 773.1 ms |
| int4 | 27.16 | 53.4% | 143.5 / 146.3 ms | 413.9 ms | 76.98 | 39.6% | 203.0 / 204.7 ms | 819.1 ms |
| mixed | 15.22 | 29.9% | 256.2 / 266.2 ms | 575.0 ms | 54.86 | 28.2% | 281.6 / 286.0 ms | 1046.5 ms |

`mixed-3way` 的 c4 / c16 对照中，全 BF16 约 50.82 / 194.45 tok/s；融合固定页的纯 INT8、纯 INT4 与 mixed 都仍明显低于全 BF16，mixed c4 为 15.22 tok/s。该结果不支持把融合路径当作吞吐收益结论。对比 [分页 QDQ 报告](2026-12-28_mixkv-paged-qdq-fused-decode-910B.md) 的 49.40 / 192.53 tok/s（mixed，约 BF16 的 98%）时要注意：那组物理 KV 页仍为 BF16，本组为固定页融合读取，两者口径不同。

## 结论

1. **融合读取修复通过数值与质量门槛。** 算子用例 2 项、attention 单测 19 项通过；smoke 三档同 forward 的 `fia_calls=8`、`fused_kv_layers=8`、`verified_fused_kv_layers=8`。离线和 Pi 输出与 `fuse_decode_kv=false` 同轮逐题一致，分别 21/28、23/28 成功。
2. **正确性回归已消除，但吞吐收益有限。** `burst-schedule` c4 从 20.74 到 24.95 tok/s（+20.3%），远低于上一版损坏融合的 46.50 tok/s；三档扫描中纯 INT8 / INT4 / mixed 仍只有全 BF16 的约 30%–60%。
3. **未完成验收。** packed 容量、27B、干净 kernel 编译和沙箱基准仍未验证；本报告只覆盖 Qwen3.5-4B 单卡无沙箱。

## 复测命令

在 MixPrecision checkout 中，先完成数值检查，再起 OpenAI 服务运行质量与吞吐。服务参数见上表；固定页融合使用 `{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":true,"verify_fused_decode_kv":false,"trace":false}}`，A/B 时只切换 `fuse_decode_kv=false/true`。

```sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 数值门槛（在 vLLM-Ascend checkout）
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
pytest -q tests/ut/attention/test_mixed_kv.py
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log verified-fused-gather.log

# 质量门槛（在 MixPrecision checkout）
for suite in ruler-niah longbench-offline bfcl-offline tau2-retail-offline; do
  python dataset/harness/run_offline_eval.py \
    --dataset "dataset/harness/${suite}.jsonl" --base-url http://127.0.0.1:8000 \
    --model qwen35-4b --concurrency 3 --send-precision \
    --output "offline-${suite}.json"
done
# Pi harness 经 kv_precision_proxy.py 接到同一服务后运行 run_pi_harness.py

# 吞吐 A/B 与三档扫描
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --base-url http://127.0.0.1:8000 --model qwen35-4b --send-precision \
  --output "burst-fused-${TAG}.json"
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url http://127.0.0.1:8000 --model qwen35-4b \
  --batch-sizes 4,16 --modes bf16,int8,int4,mixed --send-precision \
  --output fused-3way-sweep.json
```
