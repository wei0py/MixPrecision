# PR #41 方案 A 910B4 完整测试报告

日期：2026-12-30。对应 [执行计划](2026-12-29_mixkv-rsi-int8-graph.md) 的 A 线。实现分支与结果分支见 [实现记录](2026-12-29_mixkv-pr41-a-native-int8-nd.md)。本报告是独立分支的补充测试记录，不是多轮验收通过结论。

## 1. 版本与环境

| 项 | 值 |
| --- | --- |
| vLLM | `wei0py/vllm` `mixkv/v0.35.0-int4` `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3`（未修改） |
| vLLM-Ascend | `wei0py/vllm-ascend`分支 `goal/pr41-a-int8-nd-direct` `062ec4a09e3d6b2bbf901af335e5060da255dc97`（基于 `cdeffbd2bd9b0b74020773471ebcee436eff490a`） |
| MixPrecision 文档分支 | `goal/pr41-a-int8-nd-direct`（基于 PR #41 的 `beb94d92e34510b7698247591700fea7c1812648`） |
| 模型 | Qwen3.5-4B，BF16 权重与激活，单卡 Ascend 910B4（32GB） |
| 环境 | `TP=PP=DP=1`，CANN 9.3.0.P253，torch 2.13.0+cpu / torch_npu 2.13.0.post1，Python 3.12.13 |
| 缓存 | MixKV fixed pages，`max_model_len=17408`，`max_num_seqs=16`，chunked prefill 开启，prefix caching 关闭 |
| 隔离 | 独立工作树和独立单卡，不修改 Co-RSI 工作树 |

## 2. 候选配置与测试命令

候选服务配置（性能计时 `trace=false`；正确性验证时另加 `trace=true, verify_fused_decode_kv=true`）：

```json
{
  "mixed_kv_cache_config": {
    "enabled": true,
    "packed_pages": false,
    "optimize_decode": true,
    "fuse_decode_kv": true,
    "fuse_decode_kv_write": false,
    "verify_fused_decode_kv": false,
    "trace": false,
    "native_int8_decode": true
  }
}
```

原生 BF16 对照配置：

```json
{"mixed_kv_cache_config": {"enabled": false}}
```

服务启动命令（`$MODEL` 指向 Qwen3.5-4B 目录）：

```bash
vllm serve "$MODEL" \
  --host 127.0.0.1 --port 18082 --dtype bfloat16 --kv-cache-dtype auto \
  --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
  --tensor-parallel-size 1 --max-model-len 17408 --gpu-memory-utilization 0.5 \
  --max-num-seqs 16 --additional-config "$CONFIG_JSON"
```

基准客户端命令（使用仓库内 `dataset/mixkv-perf/run_mixed_bench.py`）：

```bash
# 纯 INT8 candidate: mixed-3way 全 63 请求 c16
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url http://127.0.0.1:18082 --model "$MODEL" \
  --concurrency 16 --timeout 180 --send-precision --precision-override int8 \
  --output mixed3-int8.json

# 同卡同轮 BF16: mixed-3way 全 63 请求 c16（不发送 kv_cache_precision）
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url http://127.0.0.1:18082 --model "$MODEL" \
  --concurrency 16 --timeout 180 --output mixed3-bf16.json

# burst-schedule 混合格式回退 c4
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl \
  --base-url http://127.0.0.1:18082 --model "$MODEL" \
  --concurrency 4 --timeout 180 --send-precision --schedule \
  --output burst-mixed.json

# custom-16384 单请求纯 INT8
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/custom-16384.jsonl \
  --base-url http://127.0.0.1:18082 --model "$MODEL" \
  --concurrency 1 --timeout 180 --limit 1 --send-precision --precision-override int8 \
  --output custom16k-int8.json
```

## 3. 功能正确性测试

### 3.1 CPU 单测

```bash
PYTHONPATH="$VLLM_ASCEND_SRC:$VLLM_SRC" python -m pytest -q \
  tests/ut/attention/test_mixed_kv_native_c8.py \
  tests/ut/attention/test_paged_c8.py
```

结果：`20 passed`（新增 `test_mixed_kv_native_c8.py` 覆盖 prefill/decode 原生路径、跨页写入、INT8 页内容、纯 decode 1 次 FIA 调用与无历史 gather；既有 `test_paged_c8.py` 19 项通过）。

### 3.2 混合精度 smoke 与 trace 校验

候选服务配置加 `trace=true, verify_fused_decode_kv=true`，执行：

```bash
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$MODEL" --base-url http://127.0.0.1:18082 \
  --log server-verify.log --mode int8 --optimize-decode
```

退出码 `0`，输出：

```text
chatcmpl-mixkv-probe-...: bf16 request generated 16 tokens
chatcmpl-mixkv-probe-...: int8 request generated 16 tokens
Verified mixed decode forwards: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
Verified one FIA call per layer: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
```

该 smoke 的 BF16/INT8 混合批次走旧路径，验证回退路径仍可用且混合 decode 每层 1 次 FIA。

### 3.3 纯 INT8 原生路径离线 trace

独立离线 2 请求探针（`max_model_len=2048`，两个 prompt 约 300/700 token，`kv_cache_precision=int8`，`native_int8_decode=true`，trace 开启）退出码 `0`，输出 token 一致：

```text
OUTPUTS [(8, [4310, 279, 7189, 321, 460, 279, 1534, 2552]),
         (8, [4310, 279, 7189, 321, 460, 279, 1534, 2552])]
```

trace 记录（逐条 `mixed_kv_forward` 字段）：

- prefill forward：`native_c8_layers=8`, `native_c8_decode_layers=0`, `native_c8_history_gathers=0`, `fia_calls=8`
- 每个纯 decode forward：`native_c8_layers=8`, `native_c8_decode_layers=8`, `native_c8_history_gathers=0`, `fia_calls=8`, `executed_formats={"int8":8}`
- 无 `native_c8_history_gathers` 计数；`native_int8_decode` 默认值为 `False`（`MixedKVCacheConfig().native_int8_decode == False`）

## 4. 性能结果（910B4，成对同轮）

测试数据：`dataset/mixkv-perf/mixed-3way.jsonl` 全 63 个请求，每个 prompt 253 token、固定输出 128 token，并发 16，`trace=false`。先跑候选配置，再立即跑同卡同环境 BF16 对照，使用相同模型、服务参数与客户端。

### 4.1 主要结果

| 指标 | 原生 INT8 ND | 同轮 BF16 | 相对变化 | PR #41 门槛 |
| --- | ---: | ---: | ---: | --- |
| 请求完成/成功 | 63/63 | 63/63 | — | 全部完成 |
| 总输出 tokens | 8064 | 8064 | — | — |
| 输出吞吐 (tok/s) | 208.0526 | 204.2444 | **101.9%**（比值 1.0186） | ≥95% 且力求 >100% 通过 |
| 总 wall time (s) | 38.759438 | 39.482105 | −1.8% | — |
| 端到端延迟 P50/P95 (s) | 9.545367 / 10.210571 | 9.710218 / 10.458551 | 下降 | — |
| TTFT P50/P95 (s) | 0.270297 / 0.738355 | 0.261269 / 0.718141 | P95 **+2.81%** | ≤5% 通过 |
| TPOT P50/P95 (s) | 0.072905 / 0.074736 | 0.074384 / 0.076733 | P95 **−2.60%** | ≤5% 通过 |
| 请求失败数 | 0 | 0 | — | 0 |

逐请求 TTFT 分组（同轮原始输出）：

| 分组 | INT8 P50 | INT8 P95 | BF16 P50 | BF16 P95 |
| --- | ---: | ---: | ---: | ---: |
| 第一批 16 请求 | 0.610 s | 0.739 s | 0.600 s | 0.719 s |
| 其余 47 请求 | 0.268 s | 0.286 s | 0.258 s | 0.271 s |

### 4.2 原始 summary JSON（去掉本机路径）

```json
{
  "path": "native-int8",
  "requests": 63, "ok": 63, "failed": 0,
  "completion_tokens": 8064,
  "latency_seconds": {"p50": 9.545367, "p95": 10.210571, "mean": 9.678112},
  "ttft_seconds": {"p50": 0.270297, "p95": 0.738355},
  "tpot_seconds": {"p50": 0.072905, "p95": 0.074736},
  "approx_output_tokens_per_s": 13.2257,
  "output_tokens_per_s": 208.0526,
  "completed_requests_per_s": 1.6254,
  "wall_seconds": 38.759438,
  "errors": []
}
```

```json
{
  "path": "native-bf16",
  "requests": 63, "ok": 63, "failed": 0,
  "completion_tokens": 8064,
  "latency_seconds": {"p50": 9.710218, "p95": 10.458551, "mean": 9.855375},
  "ttft_seconds": {"p50": 0.261269, "p95": 0.718141},
  "tpot_seconds": {"p50": 0.074384, "p95": 0.076733},
  "approx_output_tokens_per_s": 12.9878,
  "output_tokens_per_s": 204.2444,
  "completed_requests_per_s": 1.5957,
  "wall_seconds": 39.482105,
  "errors": []
}
```

### 4.3 回归与诊断负载

| 负载 | 配置 | 结果 | 关键指标 |
| --- | --- | --- | --- |
| `burst-schedule.jsonl` c4（混合 bf16/int8/int4 回退） | 候选 fixed pages，`native_int8_decode=true` | 64/64 成功，0 失败 | 25.3716 tok/s；TTFT P50/P95 0.327901/0.340786 s；TPOT P50/P95 0.154859/0.157650 s；wall 161.440186 s |
| `custom-16384.jsonl` 单请求（15995 prompt token，32 output token） | 候选纯 INT8，c1 | 1/1 成功 | 9.7405 tok/s；TTFT 1.259343 s；TPOT 0.065277 s；wall 3.285255 s |

## 5. 环境波动与复验说明

同一天不同时间段曾观测到单轮系统状态漂移：同负载 BF16 曾为 209.98 tok/s（TTFT P95 0.685 s）和 198.64 tok/s（TTFT P95 0.760 s），候选也相应在 194–208 tok/s 波动。因此第 4 节只把**相邻成对同轮**结果用于比较，并保留如下限制：

- 本报告是一次成对同轮 910B4 结果；PR #41 的最终验收仍建议做 2 轮以上交替复验（candidate→BF16→BF16→candidate）并记录 lower-95。
- 27B、packed KV、Sandbox Agent 题未测。
- 原生 INT8 ND 页当前是每层独立 sidecar，未计入容量收益；容量/共享页池属 D1，不在 A 线结论内。
- 原生路径回退到旧布局的驻留转换有逻辑/单测覆盖，尚未做长上下文混合切换专项压测。

## 6. 结论

本独立分支在 910B4 上实现并验证了 PR #41 方案 A 的原生 INT8 ND 直读主路径：默认关闭开关后启用，纯 INT8 decode 使用真实 INT8 ND 页与 8 层 8 次 BNSD FIA，无历史 gather；同轮成对结果满足吞吐 ≥95%（101.9%）和 TTFT/TPOT P95 增幅 ≤5% 的门槛。结论为“已验证候选”，最终验收仍需多轮复验。
