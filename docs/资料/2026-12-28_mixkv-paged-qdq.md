# MixKV 三档分页 QDQ 对照

| 组件 | 配套提交 |
| --- | --- |
| vLLM 0.35.0 | [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3) |
| vLLM-Ascend 0.35.0rc1 | [`13d022f`](https://github.com/wei0py/vllm-ascend/commit/13d022f125cb9a7bd00d45c9c9edf7fcb123914a)，分支 `mixkv/v0.35.0rc1-paged-qdq` |
| MixPrecision 压测客户端 | [`c09ceee`](https://github.com/wei0py/MixPrecision/commit/c09ceee83fb1679c4a35618fac9cf038b37854a0) |

`paged_qdq=true` 在写入新 token 时应用请求指定的 BF16、INT8 或 INT4 格式。INT8/INT4 在写入时做一次量化和反量化，随后三档共用原生 BF16 分页 cache 和 attention。只对当前行做 Triton 融合处理。低精度舍入仍生效，**物理 KV 页始终是 BF16**，这组数据用来估计去掉每轮历史展开后的性能上限。

## 上机检查

在 vLLM-Ascend checkout 执行。候选沿用原生扩展，首次使用时需 Triton-Ascend JIT。

```sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k fused_qdq
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL_DIR" --mode int4 --paged-qdq --log paged-qdq.log
```

在 Qwen3.5-4B 的一个纯 decode forward 中检查 `executed_formats={"bf16":8,"int8":8,"int4":8}`、`paged_qdq_layers=8` 和 `fused_qdq_layers=8`。smoke 会拒绝没有跑到融合写入的 trace。

## 同服务比较吞吐

沿用 PR #22 的 910B 单卡服务参数。以下命令启动分页 QDQ 服务，保持 `packed_pages`、`optimize_decode` 和 `fuse_decode_kv` 为默认关闭。

```sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype auto --enforce-eager \
  --no-async-scheduling --no-enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len 4096 --gpu-memory-utilization 0.5 --max-num-seqs 16 \
  --additional-config '{"mixed_kv_cache_config":{"enabled":true,"paged_qdq":true,"trace":false}}'
```

先预热纯 BF16、INT8、INT4 和 mixed，待首次 JIT 完成后再用 MixPrecision checkout 运行：

```sh
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl --model "$MODEL_DIR" \
  --base-url http://127.0.0.1:8000 --batch-sizes 4,16 \
  --modes bf16,int8,int4,mixed --send-precision --output paged-qdq-sweep.json
```

在同一并发档位（c4 或 c16）用各档的 `output_tokens_per_s` 除以该轮全 BF16 吞吐。对照目标是 **≥95%**，各组应完整输出 63/63，TPOT p95 无明显回退。保存两轮结果以核对波动。全 BF16 组直接走原生分页路径。

若该对照接近 BF16，下一步才在相同负载上验真正压缩的原生分页 INT8。两种模式各自记录吞吐和显存占用。

33 项相关 CPU 单测、模拟原生路径和 trace 判定通过。910B 算子编译、实机数值及吞吐待复测。
