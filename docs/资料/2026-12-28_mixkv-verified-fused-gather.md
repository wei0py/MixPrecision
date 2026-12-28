# MixKV 固定页融合读取修复与 910B 复测

| 组件 | 提交 |
| --- | --- |
| vLLM 0.35.0 | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) |
| vLLM-Ascend 0.35.0rc1 | [`e02037f`](https://github.com/wei0py/vllm-ascend/commit/e02037f281e78b2bb8f927da1e2624179b5a0382)，分支 `mixkv/v0.35.0rc1-verified-fused-gather` |

PR #24 中，关闭融合的固定页路径在离线和 Pi Harness 分别成功 21/28、23/28。打开融合后，离线只成功 2/28，Pi 只完成 11/28。融合路径的 46.50 tok/s 是该质量回归下的吞吐。分页 QDQ 保持基线质量，吞吐为同轮 BF16 的 97.5%–100.2%，物理页为 BF16。 [PR #24](https://github.com/wei0py/MixPrecision/pull/24)

新候选以 `13d022f` 为基线。固定页共用参考路径的 PyTorch KV 写入布局，将新 token 的 K/V 量化合批执行。历史读取使用独立类型的 BF16、INT8、FP32 视图，融合收集、INT4 解包和反量化，直接生成参考 FIA 顺序的 TND 输入。逐元素校验会在 FIA 之前拦截错误数据。PR #24 现有证据定位到旧融合路径，具体故障子算子仍需 910B 上复验。

## 1. 数值门槛

在 Ascend checkout 运行：

```sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --optimize-decode --fuse-decode-kv \
  --log verified-fused-gather.log
```

算子用例覆盖 ND/HND、640-token 跨页、非零存储偏移、不同格式、尾块和零值。三档 smoke 自动开启 `verify_fused_decode_kv`。Qwen3.5-4B 同一纯 decode forward 需同时记录 `fia_calls=8`、`fused_kv_layers=8`、`verified_fused_kv_layers=8`。后者要求融合收集的 K 和 V 都与参考读取逐位一致。若使用 `--base-url`，服务也要开启 `verify_fused_decode_kv=true` 和 `trace=true`。

## 2. 质量门槛

保持 PR #24 的模型快照、服务参数、四套无沙箱数据和客户端。先完成数值检查，再用以下配置复跑离线与 Pi Harness。

```json
{"mixed_kv_cache_config":{"enabled":true,"packed_pages":false,"optimize_decode":true,"fuse_decode_kv":true,"verify_fused_decode_kv":false,"trace":false}}
```

```sh
for suite in ruler-niah longbench-offline bfcl-offline tau2-retail-offline; do
    python dataset/harness/run_offline_eval.py \
      --dataset "dataset/harness/${suite}.jsonl" --model "$MODEL_DIR" \
      --concurrency 3 --send-precision --output "verified-${suite}.json"
done
```

按任务 ID 对照同轮 `fuse_decode_kv=false`，核对完成、成功和输出内容。离线与 Pi 的历史成功数分别是 21/28 和 23/28。重复单字符和集中退化应在本阶段发现。 [Pi 复测入口](../../dataset/harness/README.md)

## 3. 吞吐复测

质量过关后，在同一张 910B 上比较 `fuse_decode_kv=false/true`。两轮关闭 `verify_fused_decode_kv` 和 `trace`。保持 `optimize_decode=true`、固定页、同一模型及请求，预热后复跑 BF16/INT8 各 32 条的原 `burst-schedule`：

```sh
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl --schedule --concurrency 4 \
  --model "$MODEL_DIR" --send-precision --output "burst-verified-${TAG}.json"
```

记录各组 64/64、tok/s、TPOT p50/p95 和 TTFT p95，再补纯 INT8、纯 INT4 与三档 c4/c16。对照 `paged_qdq=true` 的吞吐时，须同时记录其 BF16 页占用。

34 项相关 CPU 单测、损坏 V 的拦截回归和模拟 trace 通过。910B 上新内核的数值、生成质量和吞吐待验证。
