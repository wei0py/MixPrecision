# 910B 纯 INT8 c16 ND 批量读取

`624d2b7` 的 910B 复测已通过逐位检查。宽分组开启后，c16 INT8 平均从 **80.52** 提高到 **87.62 tok/s**，增幅 **8.8%**，为同轮 BF16 的 **42.6%–44.5%**。独立 profile 中每层 `_gather_mixed_kv` 平均 **20.3 ms**，占设备算子总时间 **85.97%**，FIA 平均 **0.049 ms**。 [吞吐回传](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174491959) · [分项 profile](https://github.com/wei0py/MixPrecision/pull/34#issuecomment-8174593555)

`fuse_decode_int8_nd` 将 ND 页内多个 KV head 的读取交给同一个 Triton program，用块指针读取 INT8 和 FP32 scale，并把还原结果写成连续 BF16。页间留空和非零存储偏移仍由实际页跨度处理。HND 仍走已验证的宽分组路径。缓存格式及每 token/head 的量化保持原样。

## 数值和执行路径

vLLM 继续使用 [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)，vLLM-Ascend 使用候选 [`37717aa`](https://github.com/wei0py/vllm-ascend/commit/37717aaa403cd76e79ffd29e0cb71a84ea3d6cec)。也可在 [`624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db) 上应用[增量补丁](vllm-ascend-int8-c16-nd.patch)。`MODEL_DIR` 指向原 Qwen3.5-4B 快照。

```sh
git fetch https://github.com/wei0py/vllm-ascend.git mixkv/v0.35.0rc1-int8-c16-nd
git switch --detach 37717aaa403cd76e79ffd29e0cb71a84ea3d6cec
export VLLM_WORKER_MULTIPROC_METHOD=spawn

pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py -k cache_bytes

SMOKE=tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py
python "$SMOKE" --model "$MODEL_DIR" --mode int8 --pure-int8-c16 \
  --optimize-decode --fuse-decode-kv --fuse-decode-kv-write --fuse-decode-int8-wide \
  --log int8-nd-a-smoke.log
python "$SMOKE" --model "$MODEL_DIR" --mode int8 --pure-int8-c16 \
  --optimize-decode --fuse-decode-kv --fuse-decode-kv-write --fuse-decode-int8-wide \
  --fuse-decode-int8-nd --log int8-nd-b-smoke.log
```

A 和 B 都要求同一个纯 decode forward 覆盖 16 个 INT8 请求，并记录 `fused_kv_int8_wide_layers=8`、`fused_kv_write_layers=8`、`verified_fused_kv_layers=8`。A 的 `fused_kv_int8_nd_layers=0`，B 为 `8`。若 B 回退到原 gather，请回传 cache layout 和 smoke trace，核对页内 ND 行布局。

## 同卡性能复测

沿用 [PR #34 的同卡 c16 服务和客户端设置](../int8-c16/README.md#同卡-ab)。两侧都设 `WIDE_INT8=true`，在启动 JSON 中加入 `fuse_decode_int8_nd`（A=`false`，B=`true`）。先预热 BF16 和 INT8，再按 A→B→B→A 各跑一次 `mixed-3way.jsonl` 全 63 条的纯 BF16 与纯 INT8 c16。计时关闭 trace、逐位校验和 profiler。

另用相同的 16 请求做一轮配对 profile。请回传 A 的 `_gather_mixed_kv`、B 的 `_gather_nd_int8_kv` 和两个路径的 FIA 调用次数及平均耗时。性能结果仍以无 profiler 的四轮吞吐、BF16 对照、TPOT 和 TTFT 为准。

本地通过 48 项 CPU 单测、14 组缓存逐字节模拟及 ND 执行路径的 smoke trace 判定。实际 910B 算子编译、逐位一致性和吞吐待复测。
