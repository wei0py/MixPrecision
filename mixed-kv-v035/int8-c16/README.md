# 910B 纯 INT8 c16 吞吐验收

[PR #33](https://github.com/wei0py/MixPrecision/pull/33) 在同卡 `mixed-3way` 测试中记录了纯 INT8 c16 **85.35 tok/s**、BF16 c16 **199.27 tok/s**，比值 **42.8%**。INT8 和 BF16 的 TPOT p50 分别为 184.2 和 77.6 ms。请优先复测这两档。

`fuse_decode_int8_wide` 针对至少 8 个纯 INT8 请求的单 token decode。在 Qwen3.5-4B 的 256 维 KV head 上，每个 tile 从 16 行扩大到 32 行，完整历史 tile 直接读 INT8 和 scale，省去格式选择和逐元素掩码。仍用同一 INT8 payload、FP32 scale 和 FIA 接口。当前 token 写入保留融合。阶段 A 和 B 共用 PR #33 的 scale 舍入修复。

## 数值和执行路径

配套 vLLM 继续使用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)。vLLM-Ascend 使用候选 [`305c614`](https://github.com/wei0py/vllm-ascend/commit/305c61482c3cca8b8aeb46566275aec20a6d9e78)。`MODEL_DIR` 为本次测试的 Qwen3.5-4B 快照。

```sh
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-int8-c16
git switch --detach 305c61482c3cca8b8aeb46566275aec20a6d9e78
export VLLM_WORKER_MULTIPROC_METHOD=spawn

pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int8 --optimize-decode --fuse-decode-kv \
  --fuse-decode-kv-write --fuse-decode-int8-wide --log int8-c16-smoke.log
```

已有 [`339544b`](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) checkout 时，也可用 `git apply` 应用本目录的[补丁](vllm-ascend-int8-c16.patch)。补丁生成的源码树与候选一致。

要求 16 个 INT8 请求各生成 16 tokens。至少一个纯 decode forward 同时包含这 16 个请求，并记录 `fused_kv_int8_wide_layers=8`、`fused_kv_write_layers=8`、`verified_fused_kv_layers=8`、`fia_calls=8`。逐位校验失败时保留该轮日志和首个错误。

## 同卡 A/B

固定 PR #33 的 Qwen3.5-4B 快照、910B 单卡、4096 上下文、TP=1、eager、关闭 async scheduling 和 prefix caching。启动相同版本两次，只切换 `WIDE_INT8`（A=`false`，B=`true`）。测试时关闭 trace 和逐位校验。

```sh
vllm serve "$MODEL_DIR" --served-model-name qwen35-4b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype auto --enforce-eager --no-async-scheduling \
  --no-enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 \
  --gpu-memory-utilization 0.5 --max-num-seqs 16 \
  --additional-config '{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":true,"fuse_decode_kv_write":true,"verify_fused_decode_kv":false,"trace":false,"fuse_decode_int8_wide":'"$WIDE_INT8"'}}'
```

每次服务先预热 BF16 和 INT8 c16，再从 MixPrecision checkout 运行下方命令。按 A→B→B→A 顺序独立测四轮，为每轮设置唯一 `TAG`。每组 63/63 成功后比较结果。

```sh
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --model qwen35-4b \
  --base-url http://127.0.0.1:8000 --batch-sizes 16 --modes bf16,int8 \
  --send-precision --limit 16

python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --model qwen35-4b \
  --base-url http://127.0.0.1:8000 --batch-sizes 16 --modes bf16,int8 \
  --send-precision --output "int8-c16-${TAG}.json"
```

请在本 PR 回传两个引擎 SHA、CANN 和 TorchNPU 版本、smoke 的对应 trace、四轮 JSON。逐轮给出 INT8 tok/s、同轮 INT8/BF16 比值、TPOT p50/p95、TTFT p95 和失败数。先检查两轮 B 的收益是否一致，并确认 BF16 对照无明显漂移。若 B 收益有限，请从同卡 c16 的独立 profile 回传 `_gather_mixed_kv` 和 FIA 分项耗时，便于继续定位。

本地验证通过 47 项 CPU 单测、8 组 Triton 内核模拟的 ND/HND 缓存逐字节比较，以及 c16 smoke 的 trace 判定。910B 上的编译、实际数值和吞吐待测。
