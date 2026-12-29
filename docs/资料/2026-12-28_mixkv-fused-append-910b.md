# MixKV 三档 decode 合并写入与读取候选

| 组件 | 提交 |
| --- | --- |
| vLLM | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)，`mixkv/v0.35.0-int4` |
| vLLM-Ascend | [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5)，沿用 `mixkv/v0.35.0rc1-probe-paged-int8-nd` |
| 本轮 A/B 基线 | 同一构建，`fuse_decode_kv_write=false` |

ModelArts 首轮 RSI 未跑通。当前候选直接优化已通过三档生成质量验证的固定页路径。旧实现对当前 token 按精度分组，分别执行量化、cache 写入及历史读取。新实现将写入和读取合为一次 Triton 调用，每个 request/head 只在其最后一个 tile 写入当前 K/V，并把当前值直接送到 FIA 输入。历史读取仍以同一顺序恢复成 BF16 TND，每层调用一次 FIA。[前版 910B 实测](2026-12-28_mixkv-verified-fused-gather-910B.md)

该候选在固定页的同一纯 decode forward 支持 BF16、INT8、INT4，请求各自使用对应的驻留值格式。固定页仍按原方式预留显存。该候选的性能目标是减少 KV 准备的调度和内存往返，实际收益取决于纯 decode 占比和历史 K/V 恢复成本。原生 INT8 ND 直读、物理压缩容量和整模吞吐各自验收。

## 增量切换与正确性

在服务器已有的 vLLM-Ascend checkout 内运行以下命令。

```sh
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-probe-paged-int8-nd
git switch --detach 339544b0f1641b114903d344a8d1fe8fe95c9cd5
export VLLM_WORKER_MULTIPROC_METHOD=spawn
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --fuse-decode-kv-write --log fused-append-smoke.log
```

算子测试要比较 ND/HND 布局的完整 cache bytes 和 FIA 输入，覆盖 640-token 跨页、非零存储偏移、INT4 打包和尾块。三档 smoke 应在同一纯 decode forward 看到 BF16、INT8、INT4 各 8 层，且 `fia_calls=8`、`fused_kv_write_layers=8`、`verified_fused_kv_layers=8`。校验独立对比当前 token 写入的码值与 scale，并校验完整 FIA 输入。

## 同卡性能和质量 A/B

在 910B4 用同一模型快照、服务参数、数据和顺序。公共 MixKV 配置如下。A 组设 `fuse_decode_kv_write=false`，B 组设 `true`。

```json
{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":true,"fuse_decode_kv_write":true,"verify_fused_decode_kv":false,"trace":false}}
```

1. 先按固定页实测口径跑离线与 Pi 的 28 道无沙箱题，对比同轮 A 组的逐题完成、成功及输出。确认生成质量后再计时。[质量与服务参数](2026-12-28_mixkv-verified-fused-gather-910B.md)
2. 在同卡交错跑 A/B。先跑 `burst-schedule` c4，再跑 `mixed-3way` 的 c4/c16，记录完成数、错误、输出 tok/s 及 TTFT/TPOT p95。以同轮 `bf16` 档作为全 BF16 对照，分别列出三档 mixed 相对 A 组及全 BF16 的吞吐比。[引擎 runner](../../dataset/mixkv-perf/README.md)
3. 若新路径质量失败或发生 Triton 编译错误，回传完整算子或 worker 日志，用 `fuse_decode_kv_write=false` 回到已验固定页路径。质量验证时开启 trace 和逐位校验，计时按上方配置运行。

```sh
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --base-url http://127.0.0.1:8000 --model qwen35-4b --send-precision \
  --output "burst-fused-append-${TAG}.json"
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --batch-sizes 4,16 \
  --base-url http://127.0.0.1:8000 --model qwen35-4b --send-precision \
  --modes bf16,int8,int4,mixed --output "sweep-fused-append-${TAG}.json"
```

本地 42 项 MixKV、packed 和 ND 相关 CPU 用例通过。CPU 解释执行核对了 4 组完整 cache byte 与输出对照。910B 的 Triton 编译、三档生成与吞吐待实机验收。
