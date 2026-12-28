# MixKV 三档分页 QDQ 与固定页融合 decode 910B 测试（2026-12-28）

日期：2026-12-28。对象：MixPrecision `main` [`ad934a0`](https://github.com/wei0py/MixPrecision/commit/ad934a0) 上的 `dataset/mixkv-perf` 与无沙箱 `dataset/harness`。引擎为 [vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) + [vLLM-Ascend `13d022f`](https://github.com/wei0py/vllm-ascend/commit/13d022f125cb9a7bd00d45c9c9edf7fcb123914a)（分支 `mixkv/v0.35.0rc1-paged-qdq`，包含融合 decode 提交 [`8894679`](https://github.com/wei0py/vllm-ascend/commit/88946791a5c56e93028188f27aa7130a1f8784df)）。模型 Qwen3.5-4B，Ascend 910B 单卡，`TP=PP=DP=1`；测试用两张卡并行执行不同服务。

本报告记录候选分支的对比测试，**不是验收通过**。27B 与需要沙箱的基准未测。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡 |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | 0.35.0，`08bdd90` |
| vLLM-Ascend | `13d022f`（paged QDQ，含融合 decode `8894679`） |
| 模型 | Qwen3.5-4B |
| MixPrecision | `main` `ad934a0` |
| 服务 | `--dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling --no-enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --gpu-memory-utilization 0.5 --max-num-seqs 16` |
| 测试 | `mixed_kv_cache_config.enabled=true`，`packed_pages=false`，`trace=false` |

## 1. 三档分页 QDQ 对照

### 功能 smoke

`mixed_kv_smoke.py --mode int4 --paged-qdq` 通过。三档请求在同一个纯 decode forward 中执行，smoke 确认融合 QDQ 与原生分页在每一层生效；相关单测 `tests/ut/attention/test_mixed_kv.py` 18 项通过。

### 同服务吞吐对照

服务配置 `paged_qdq=true`，`optimize_decode=false`、`fuse_decode_kv=false`、`trace=false`。先分别预热 BF16、INT8、INT4 与 mixed，再运行 `run_batch_sweep.py` 对 `mixed-3way.jsonl` 全 63 条、`bf16/int8/int4/mixed`、并发 c4/c16 扫描。8 组全部 **63/63 成功，0 失败**。

| 模式 | c4 输出 tok/s | 相对 BF16 | c16 输出 tok/s | 相对 BF16 |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 50.25 | 100.0% | 195.56 | 100.0% |
| int8 | 49.31 | 98.1% | 190.64 | 97.5% |
| int4 | 49.67 | 98.8% | 195.93 | 100.2% |
| mixed | 49.40 | 98.3% | 192.53 | 98.5% |

TPOT p95 / TTFT p95：

| 模式 | c4 TPOT p95 | c4 TTFT p95 | c16 TPOT p95 | c16 TTFT p95 |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 78.5 ms | 219.1 ms | 79.8 ms | 411.4 ms |
| int8 | 79.9 ms | 224.7 ms | 81.9 ms | 414.8 ms |
| int4 | 79.3 ms | 224.5 ms | 79.6 ms | 414.5 ms |
| mixed | 79.5 ms | 220.0 ms | 81.1 ms | 412.9 ms |

该组相对 BF16 的吞吐比在 c4 为 98.1%–100.0%，在 c16 为 97.5%–100.2%，达到报告设定的 ≥95% 对照目标。注意物理 KV 页仍为 BF16，这组数据不代表真实压缩带来的容量收益。

### Harness 质量

服务配置 `paged_qdq=true`，无沙箱四套离线集与 Pi harness 均为完成数 28/28。

| 入口 | 四套集合计完成 | 成功 | 分集 |
| --- | ---: | ---: | --- |
| 离线客户端 | 28/28 | 21/28 | RULER 6/6，LongBench 6/6，BFCL 5/8，τ² Retail 4/8 |
| Pi harness | 28/28 | 23/28 | RULER 6/6，LongBench 6/6，BFCL 5/8，τ² Retail 6/8 |

## 2. 固定页融合 decode A/B

### 功能 smoke

`mixed_kv_smoke.py --mode int4 --optimize-decode --fuse-decode-kv` 通过。smoke 确认三档混批路径中每层只调用一次 FIA，且融合 KV 准备在每一层生效。

### 吞吐 A/B

同一 `burst-schedule.jsonl`（BF16/INT8 各 32 条）、`--schedule --concurrency 4`、关闭 trace，只切换 `fuse_decode_kv=false/true`。

| `fuse_decode_kv` | 成功/失败 | 输出 tok/s | TPOT p50 / p95 | TTFT p50 / p95 | wall |
| --- | --- | ---: | --- | --- | ---: |
| false | 64/0 | 20.42 | 193.2 ms / 194.6 ms | 338.8 ms / 454.7 ms | 200.6 s |
| true | 64/0 | 46.50 | 79.4 ms / 124.1 ms | 339.1 ms / 598.1 ms | 88.1 s |

开启融合 decode 后输出吞吐约提升 **2.28×**，TPOT p50 从约 193 ms 降到 79 ms；64/64 请求均完整返回。但该结果**不能作为可用优化通过**，原因见下一节。

### Harness 质量回归

在同一分支上对比三种服务配置（`optimize_decode=true` 的固定页路径）：

| 服务配置 | 离线完成 / 成功 | Pi 完成 / 成功 |
| --- | ---: | ---: |
| `paged_qdq=true` | 28 / 21 | 28 / 23 |
| `optimize_decode=true, fuse_decode_kv=false` | 28 / 21 | 28 / 23 |
| `optimize_decode=true, fuse_decode_kv=true` | 28 / **2** | **11 / 8** |

关闭融合 decode 的两种配置结果一致，说明基础混批与 Harness 接线正常。`fuse_decode_kv=true` 时生成内容大量退化为重复单字符（例如 `K7F!!!!...`、`T!!!!...`），离线 28 题仅 2 题成功，Pi 有 17 题未完成；这表现为融合 decode 路径读取/写入后的数值或缓存内容异常，阻塞验收。

## 结论

1. **三档分页 QDQ 对照完成且质量正常。** `mixed-3way` c4/c16 八个模式并发组全部 63/63 成功，三档与 mixed 吞吐为同轮 BF16 的 97.5%–100.2%；离线与 Pi Harness 成功率与既有基线一致（21/28、23/28）。物理页仍为 BF16，下一步若继续该方向，应验证真正压缩的原生分页 INT8。
2. **固定页融合 decode 吞吐提升明显但存在正确性回归。** `burst-schedule` c4 从 20.42 tok/s 提升到 46.50 tok/s（约 2.28×），但 `fuse_decode_kv=true` 时 Harness 生成退化为重复单字符，离线仅 2/28 成功、Pi 仅完成 11/28。需要定位融合 KV 读写路径的数值/布局问题后重新做质量与数值验证。
3. 两项新能力均未完成验收。27B、packed 容量与需要沙箱的基准本轮未测。

## 复测命令

在 MixPrecision checkout 中使用配套 vLLM / vLLM-Ascend 服务运行：

```sh
# paged QDQ：先 smoke，再扫描 c4/c16
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k fused_qdq
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --paged-qdq --log paged-qdq.log
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --model "$MODEL_DIR" \
  --base-url http://127.0.0.1:8000 --batch-sizes 4,16 \
  --modes bf16,int8,int4,mixed --send-precision --output paged-qdq-sweep.json

# 固定页融合 decode：A/B 只切换 fuse_decode_kv
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --model "$MODEL_DIR" --send-precision --output "burst-fused-${TAG}.json"
```

服务参数见上方环境表；paged QDQ 使用 `{"mixed_kv_cache_config":{"enabled":true,"paged_qdq":true,"trace":false}}`，融合 decode A/B 使用 `{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":false/true,"trace":false}}`。
