# MixKV 引擎性能压测报告（910B，2026-12-26）

日期：2026-12-26。对象：`dataset/mixkv-perf` 引擎吞吐数据集。环境为现行 mixkv v0.35 栈（vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1），模型 Qwen3.5-4B，Ascend 910B 单卡（TP=PP=DP=1）。本报告为**引擎压测结果**，不是 Agent 成功率评测，也不是验收通过。

## 结论

1. **功能上同一 decode forward 混用 BF16/INT8 KV 再次得到确认**：`burst-schedule.jsonl` 运行中 worker trace 记录 1008 个混合 decode forward（992 个 2×BF16 + 2×INT8，16 个 1×BF16 + 2×INT8），全部 8 个 full attention 层完整执行 `executed_formats={"bf16": 8, "int8": 8}`，请求数为 64/64 全部成功，无失败。
2. **性能上当前 INT8 与同 forward 混批均未显示收益，反而明显慢于 BF16**：
   - 纯 BF16（对照组）`custom-1024` c4 输出吞吐约 53.3 tok/s；
   - MixKV 开启后纯 BF16 约 52.9 tok/s，开启混批开关与 trace 的额外开销在吞吐上约 -2%～+1%（`custom-256` 单点 -5.6%，存在明显 TTFT 波动）；
   - 同一服务上纯 INT8 输出吞吐约 24.5 tok/s，单 token 耗时约为 BF16 的 2.1 倍；
   - `burst-schedule` 同 forward 混批（2×BF16 + 2×INT8）输出吞吐约 19.7 tok/s，相对对照全 BF16（53.1 tok/s）下降约 2.7 倍，也低于纯 INT8 的 24.5 tok/s；
   - 所有用例请求全部成功（`failed=0`）。
3. **`mixed-25/50/75.jsonl` 在 c4 下没有实际触发同 batch 混批**：三份数据集均把 INT8 请求排在前面、BF16 排在后面。客户端 c4 按文件顺序发请求，先并行跑完 INT8 块，再并行跑 BF16 块。worker trace 中 1008 个混合 forward 全部发生在最后的 `burst-schedule` 运行中（其文件内精度交替排列）；`mixed-25/50/75` 的耗时就是两种纯精度吞吐的加权结果。
4. `sharegpt-like.json` 的 completion 字段均为 `"ok"`（2 字符），被 `vllm bench serve` 默认最小长度校验过滤为空样本，需加 `--sharegpt-output-len 128` 才能压测。
5. 当前未测容量收益（KV 显存占用、更高并发下的容量）、未测 `auto` 在线转换对吞吐的影响、未测 `packed_pages` 压测、未测 910C。

## 环境与版本

| 项 | 值 |
| --- | --- |
| 设备 | Ascend 910B（32GB），单卡，`TP=PP=DP=1` |
| CANN | 9.3.0.P253，aarch64 |
| Python | 3.12.13 独立 venv |
| torch / torch_npu | 2.13.0+cpu / 2.13.0.post1 |
| vLLM | wei0py/vllm `mixkv/v0.35.0`，提交 [`e2120b8009`](https://github.com/wei0py/vllm/commit/e2120b800995031648c869165fe235298a747921)，`vllm.__version__ == 0.35.0` |
| vLLM-Ascend | wei0py/vllm-ascend `mixkv/v0.35.0rc1`，提交 [`6d6320708b`](https://github.com/wei0py/vllm-ascend/commit/6d6320708b49e951da3059d8d52402d36ee3c752) |
| 模型 | Qwen3.5-4B（hybrid：32 层，8 层 full attention + 24 层 linear attention/GDN） |

本地构建 workaround 与 [2026-12-26 mixkv v0.35 910B 实测](2026-12-26_mixkv-v0.35_910B实测.md) 相同：预编译 `libvllm_ascend_kernels.so`、复用 `_cann_ops_custom/vendors`、未合入分支的本地 CMake 选项；运行时设置 `VLLM_WORKER_MULTIPROC_METHOD=spawn`。

## 测试配置

### 服务端

对照端（未开启混批）：

```bash
vllm serve "$MODEL_DIR" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
  --tensor-parallel-size 1 --max-model-len 4096 \
  --gpu-memory-utilization 0.5
```

MixKV 端在上述命令上增加：

```bash
--additional-config '{"mixed_kv_cache_config":{"enabled":true,"trace":true,"packed_pages":false}}'
```

公共参数：`max_model_len=4096`，`gpu_memory_utilization=0.5`，未显式设置 `max_num_seqs` 与 `block-size`；Qwen3.5-4B hybrid 模型实际 attention block size 被页对齐为 640 tokens，KV cache 约 82,329 tokens（Maximum concurrency for 4,096 tokens per request: 20.10x）。

### 客户端

- 基础负载：`vllm bench serve --backend openai --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" --endpoint /v1/completions ... --ignore-eos --save-result`
- 混精/突发负载：`python dataset/mixkv-perf/run_mixed_bench.py --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" ... --output <json>`
- `run_mixed_bench.py` 使用 `/v1/chat/completions` 流式接口；`vllm bench serve` 使用 `/v1/completions` 非流式接口。两者绝对耗时口径不同，跨客户端只做趋势参考，不直接相减。

## 1. 对照端（未开启 mixed_kv_cache_config，全 BF16）

### 1.1 `vllm bench serve`

| 用例 | 成功/失败 | 耗时(s) | 请求吞吐(req/s) | 输出吞吐(tok/s) | 总吞吐(tok/s) | 平均 TTFT(ms) | P99 TTFT(ms) | 平均 TPOT(ms) | P99 TPOT(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| custom-256 c4 | 64/0 | 77.56 | 0.83 | 52.81 | 113.04 | 193.43 | 228.85 | 73.85 | 75.25 |
| custom-1024 c1 | 64/0 | 572.58 | 0.11 | 14.31 | 41.47 | 106.79 | 217.96 | 69.60 | 72.53 |
| custom-1024 c4 | 64/0 | 153.72 | 0.42 | 53.29 | 154.46 | 194.89 | 224.51 | 74.10 | 76.52 |
| custom-2048 c4 | 32/0 | 76.74 | 0.42 | 53.37 | 246.85 | 201.50 | 269.34 | 73.93 | 75.51 |
| sharegpt-like c4（`--sharegpt-output-len 128`） | 48/0 | 119.00 | 0.40 | 51.63 | 163.36 | 229.27 | 503.94 | 76.26 | 79.29 |
| prefix-share c4 | 32/0 | 39.49 | 0.81 | 51.86 | 438.35 | 262.69 | 299.47 | 74.14 | 75.36 |

### 1.2 `run_mixed_bench.py`（不发送精度字段，全 BF16）

| 用例 | 成功/失败 | 总耗时(s) | 请求吞吐(req/s) | 输出吞吐(tok/s) | 请求延迟 P50(s) | 请求延迟 P95(s) | TTFT P50/P95(ms) | 单请求平均 TPOT(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed-50 文件，全 BF16 c4 | 64/0 | 152.37 | 0.42 | 53.76 | 9.5005 | 9.6719 | 201.56 / 210.18 | 73.4 |
| burst-schedule 文件，全 BF16 c4 | 64/0 | 77.10 | 0.83 | 53.13 | 4.8074 | 4.8733 | 200.88 / 207.45 | 73.4 |

## 2. MixKV 端（开启 mixed_kv_cache_config，trace=true）

### 2.1 基础负载（全请求不指定精度，即全部 BF16）

| 用例 | 成功/失败 | 耗时(s) | 请求吞吐(req/s) | 输出吞吐(tok/s) | 总吞吐(tok/s) | 平均 TTFT(ms) | P99 TTFT(ms) | 平均 TPOT(ms) | P99 TPOT(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| custom-256 c4 | 64/0 | 82.19 | 0.78 | 49.84 | 106.68 | 263.21 | 297.47 | 77.33 | 78.58 |
| custom-1024 c1 | 64/0 | 566.16 | 0.11 | 14.47 | 41.94 | 107.94 | 207.49 | 68.80 | 70.19 |
| custom-1024 c4 | 64/0 | 154.93 | 0.41 | 52.87 | 153.25 | 195.69 | 219.66 | 74.69 | 76.64 |
| custom-2048 c4 | 32/0 | 78.54 | 0.41 | 52.15 | 241.19 | 206.58 | 269.77 | 75.66 | 78.54 |
| sharegpt-like c4（`--sharegpt-output-len 128`） | 48/0 | 119.24 | 0.40 | 51.53 | 163.04 | 205.27 | 251.08 | 76.61 | 77.68 |
| prefix-share c4 | 32/0 | 40.17 | 0.80 | 50.98 | 430.98 | 238.02 | 558.23 | 75.88 | 79.31 |

对照差值（MixKV 相对对照，仅基础负载，MixKV 侧含 `trace=true`）：

| 用例 | 输出吞吐变化 | 总吞吐变化 | 平均 TTFT 变化 | 平均 TPOT 变化 |
| --- | --- | --- | --- | --- |
| custom-256 c4 | -5.6% | -5.6% | +36.1% | +4.7% |
| custom-1024 c1 | +1.1% | +1.1% | +1.1% | -1.1% |
| custom-1024 c4 | -0.8% | -0.8% | +0.4% | +0.8% |
| custom-2048 c4 | -2.3% | -2.3% | +2.5% | +2.3% |
| sharegpt-like c4 | -0.2% | -0.2% | -10.5% | +0.5% |
| prefix-share c4 | -1.7% | -1.7% | -9.4% | +2.3% |

说明：基础负载只开混批开关，没有 per-request 精度，看到的是开关与 trace 开销及运行波动，未发现系统性吞吐回退（custom-256 的 TTFT 与吞吐偏差需要复测确认）。

### 2.2 单精度与混合精度（`run_mixed_bench.py`，`--send-precision`，c4）

| 用例 | 成功/失败 | 总耗时(s) | 请求吞吐(req/s) | 输出吞吐(tok/s) | 延迟 P50 / P95(s) | TTFT P50 / P95(ms) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mixed-50 全 BF16（`--precision-override bf16`） | 64/0 | 158.69 | 0.4033 | 51.62 | 9.8887 / 10.2697 | 282.44 / 292.20 | 64 请求，单请求 TPOT=76.0ms |
| mixed-50 全 INT8（`--precision-override int8`） | 64/0 | 334.05 | 0.1916 | 24.52 | 20.8086 / 21.1149 | 411.30 / 421.22 | 64 请求，单请求 TPOT=161.2ms |
| mixed-50 数据集（32 BF16 + 32 INT8） | 64/0 | 243.18 | 0.2632 | 33.69 | 20.4351 / 20.5989 | 293.82 / 414.27 | 分批执行，未见同 forward 混批 |
| mixed-25 | 64/0 | 200.05 | 0.3199 | 40.95 | 9.8055 / 20.6809 | 283.16 / 421.25 | 48 BF16 + 16 INT8；分批执行 |
| mixed-75 | 64/0 | 286.47 | 0.2234 | 28.60 | 20.5679 / 20.6313 | 407.53 / 413.68 | 16 BF16 + 48 INT8；分批执行 |
| burst-schedule（`--schedule`，32 BF16 + 32 INT8） | 64/0 | 207.78 | 0.3080 | 19.71 | 12.9842 / 13.0122 | 376.16 / 380.18 | **同 forward 混批实际发生** |

按精度拆分（`run_mixed_bench.py` 结果文件）：

| 用例 | 精度 | 请求数 | 平均延迟(s) | 平均 TTFT(ms) | 平均 TPOT(ms) |
| --- | --- | --- | --- | --- | --- |
| control mixed-50 全 BF16 | 未发送/默认 BF16 | 64 | 9.522 | 194.6 | 73.4 |
| mixkv mixed-50 全 BF16 | bf16 | 64 | 9.916 | 265.7 | 76.0 |
| mixkv mixed-50 全 INT8 | int8 | 64 | 20.875 | 405.7 | 161.2 |
| mixkv mixed-50 | bf16 | 32 | 9.813 | 265.7 | 75.2 |
| mixkv mixed-50 | int8 | 32 | 20.581 | 392.9 | 159.0 |
| mixkv mixed-25 | bf16 | 48 | 9.786 | 268.2 | 74.9 |
| mixkv mixed-25 | int8 | 16 | 20.648 | 392.7 | 159.5 |
| mixkv mixed-75 | bf16 | 16 | 9.869 | 272.7 | 75.6 |
| mixkv mixed-75 | int8 | 48 | 20.580 | 393.7 | 158.9 |
| control burst 全 BF16 | 未发送/默认 BF16 | 64 | 4.815 | 191.4 | 73.4 |
| mixkv burst 混批 | bf16 | 32 | 12.978 | 348.5 | 200.5 |
| mixkv burst 混批 | int8 | 32 | 12.983 | 375.1 | 200.1 |

### 2.3 同 forward 混批 trace 核对

解析 MixKV worker 日志中 `mixed_kv_forward` 记录：

- 共 25,236 条 forward trace；同 forward 调度格式含 `bf16` 与 `int8` 的共 1,024 条，其中可判定为混合 decode 的 1,008 条。
- 1,008 条混合 decode 全部发生在最后执行的 `burst-schedule` 运行（记录 id 24199–25236）；`mixed-25/50/75` 运行期间没有混合 decode forward。
- 组成：992 个 forward 为 2 个 BF16 请求 + 2 个 INT8 请求，16 个为 1 个 BF16 + 2 个 INT8；decode batch size 为 4（992 次）或 3（16 次）。
- 所有混合 forward 都满足 `attention_layers == expected_attention_layers == 8` 且 `executed_formats == {"bf16": 8, "int8": 8}`，无层缺失。
- `converted_layers` 均为 0（本次未发送 `auto` 精度，无在线转换）。

样例混合 forward：

```json
{
  "id": 24199,
  "attention_layers": 8,
  "expected_attention_layers": 8,
  "executed_formats": {"bf16": 8, "int8": 8},
  "converted_layers": 0,
  "formats": {
    "chatcmpl-...-a": "bf16",
    "chatcmpl-...-b": "int8",
    "chatcmpl-...-c": "bf16",
    "chatcmpl-...-d": "int8"
  }
}
```

## 3. 观察与分析

1. **纯 INT8 KV 的算力路径明显慢于 BF16**：相同输入/输出长度下，全 INT8（20.88s/请求，TPOT 161ms）约为全 BF16（9.92s/请求，TPOT 76ms）的 2.1 倍；TTFT 也从约 266ms 增至约 406ms。当前结果说明 INT8 带来的 KV 显存节省尚未转化为吞吐收益。
2. **同 forward 混批当前有额外开销**：`burst-schedule` 每步稳定混合 2×BF16 + 2×INT8，吞吐 19.7 tok/s，比全 BF16（53.1 tok/s）低约 2.7 倍，比纯 INT8（24.5 tok/s）低约 20%。且混批时 BF16 与 INT8 请求的 TPOT 都被拉平到约 200ms（全 BF16 为 75ms、纯 INT8 为 159ms），说明同一步内的混合执行成本高于单独执行任一精度。该结论基于单模型、单卡、当前 CANN/算子环境，需排查是否存在格式转换、双 kernel 串行或 fallback 路径导致；需要 profiling 进一步定位。
3. **同 batch 混批的压测方法需要修正**：`mixed-25/50/75.jsonl` 按精度分块排列，c4 客户端按顺序发请求不会混批。若要用这些文件测混批，应在客户端按请求交错/打乱顺序发送，或把并发度提高到超过前一段 INT8 请求数（32），或直接使用 `burst-schedule.jsonl`。修正前，`mixed-25/50/75` 的结果只能反映各精度比例下的加权吞吐，不能当作混批开销证据。
4. **`trace=true` 仅用于验证**：性能对比建议 `trace=false`；本次 MixKV 侧基础负载与混批运行均带 trace，因此与对照端的差异混入了 trace 开销和运行波动。
5. **ShareGPT 数据集需要参数适配**：`sharegpt-like.json` 的 gpt turn 只有 `"ok"`，被 `vllm bench serve` 最小长度过滤，必须使用 `--sharegpt-output-len 128`（或修改生成器）。本次已用该参数补齐对照与 MixKV 结果。

## 4. 后续建议

1. 用 `trace=false` 重跑关键对比（custom-1024 c4、mixed-50/25/75、burst），并对 `mixed-25/50/75` 客户端按请求交错发送，确认真正的同 batch 混批吞吐与开销。
2. 对 INT8 attention 和同 forward 混合路径做 profiling，确认 2.1× / 2.7× 慢速来自何处；若为已知实现限制，在算子优化前不建议在高吞吐场景启用 INT8 或同 forward 混批。
3. 增加容量维度测试（KV cache token 容量、高并发下是否可多容纳请求），以及 `packed_pages=true`、`--max-model-len` 调大后的压测。
4. 补齐 `auto` 精度（BF16→INT8 在线转换）在压测中的行为与转换开销。
5. 复测 `custom-256` 的 TTFT/吞吐偏差，排除 trace 与运行波动影响。

## 5. 复现说明

- 所有用例 `failed=0`，输出 token 数符合数据集设定（mixed 系列每请求 128 tokens，burst/custom-256 每请求 64 tokens），`--ignore-eos` 保证生成长度一致。
- 原始结果 JSON 与服务日志留在测试机临时目录，未收入仓库；报告中的数字可直接从 `vllm bench serve --save-result` 结果与 `run_mixed_bench.py --output` 结果复核。
- 本报告不含本机路径、物理卡号和临时日志路径。
