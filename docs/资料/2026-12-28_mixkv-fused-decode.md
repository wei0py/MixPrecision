# MixKV 固定页融合 decode 候选

[vLLM `08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) 配套 [vLLM-Ascend `8894679`](https://github.com/wei0py/vllm-ascend/commit/88946791a5c56e93028188f27aa7130a1f8784df)，Ascend 分支为 `mixkv/v0.35.0rc1-fused-decode-kv`。候选从 910B 已测的 Ascend `47d1bbb` 派生，沿用已有原生扩展。新增算子由 Triton-Ascend 在设备上编译。

## PR #22 的指标与瓶颈

| 指标 | 结果 |
| --- | --- |
| 固定页 BF16/INT8 `burst-schedule` c4，trace 关闭 | `optimize_decode` 开关前后 19.49 → 20.72 tok/s，TPOT p50 203 → 190 ms |
| `mixed-3way` c4，trace 打开 | 全 BF16 37.15、全 INT8 25.67、全 INT4 24.20、三档混批 12.45 tok/s |
| `mixed-3way` c4，trace 打开，TPOT p50 | 全 BF16 107、全 INT8 152、全 INT4 161、三档混批 315 ms |

纯 INT8、纯 INT4 在 c1 已比 BF16 慢，说明单格式量化也有额外开销。纯 BF16 使用原生分页 attention。量化路径每层都量化写入最新 K/V，再 gather 整段可见 KV、读取 scale、解包 INT4 并还原 BF16，最后交给 FIA。三档混批还有按格式整理 Q/K/V 和拼接各段 BF16 历史的开销。固定页仍按 BF16 大小分配，低精度也没有让这组测试容纳更多请求。上述开销来自路径分析，具体耗时占比待 NPU profile。 [PR #22](https://github.com/wei0py/MixPrecision/pull/22)

新开关 `fuse_decode_kv` 把 K/V 写入合成一次 Triton 发射，将分页读取、INT4 解包和反量化合成另一次发射，直接按请求顺序写入 FIA 的 TND 缓冲。每层继续调用一次 BF16 FIA。适用于固定页、每请求一个 token 的纯 decode 和 64/128/256 head size。发生 resident downshift 或含 prefill 的 step 走已有路径。固定页布局、量化方法与三档 API 沿用基线。

## 910B 测试

先在 vLLM-Ascend checkout 运行算子测试和三档 smoke。算子测试覆盖 640-token 跨页、ND/HND、零行和舍入，并检查 BF16 TND 与缓存字节。

```sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv --log fused-decode.log
```

对 Qwen3.5-4B，需在同一个纯 decode forward 中观察到 `executed_formats={"bf16":8,"int8":8,"int4":8}`、`fia_calls=8` 和 `fused_kv_layers=8`。

性能测量沿用报告的服务参数，固定模型快照、卡、客户端、页布局和 `optimize_decode=true`，把以下 JSON 传给 `--additional-config`。每轮先预热各格式。等首次 JIT 结束后再计时。

```json
{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":true,"trace":false}}
```

A/B 两轮只切换 `fuse_decode_kv=false/true`，每轮设置对应的 `TAG=off/on`。在 MixPrecision checkout 运行：

```sh
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --model "$MODEL_DIR" --send-precision --output "burst-${TAG}.json"
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --batch-sizes 1,4,16 \
  --model "$MODEL_DIR" --modes bf16,int8,int4,mixed --send-precision \
  --output "sweep-${TAG}.json"
```

先比较 64/64 全量输出的 burst。再比较 c1 的纯 INT8/INT4、c4 和 c16 的三档混批，以及同轮全 BF16。记录输出吞吐、TPOT p50/p95、TTFT p95 和失败数。首轮 burst 使用 BF16/INT8 各 32 条，三档共 63 条的 fixture 用于 sweep。

31 项 Ascend 相关 CPU 测试与模拟 trace 通过。MixPrecision 在 PR #22 上的 46 项测试通过。910B 算子编译、缓存字节对照、实机 smoke 和吞吐待复测。
