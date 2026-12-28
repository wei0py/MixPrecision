# MixKV 引擎性能对照数据集

用来回答：**同 batch 混精度 KV 的 vLLM，相对未实现该能力的同版本，吞吐 / 时延 / 容量有没有提升。**

这不是 Agent 成功率评测。无沙箱质量题在 [`../harness/`](../harness/README.md)，需要容器的 SWE / Terminal 在 [`../sandbox/`](../sandbox/README.md)（当前环境不要跑）。选型依据见 [Benchmark 选型报告](../../docs/benchmark-selection-report.md) 的「vLLM Bench Serve」一行（5/5）。

对照两端：

| 端 | 栈 | 请求精度 |
| --- | --- | --- |
| **未实现混批（对照）** | 上游 vLLM 0.35.0 + vLLM-Ascend 0.35.0rc1，或 mixkv 关闭 `mixed_kv_cache_config` | 全部 BF16，不能按请求混 INT8 |
| **MixKV** | [wei0py/vllm](https://github.com/wei0py/vllm) `mixkv/v0.35.0` + [wei0py/vllm-ascend](https://github.com/wei0py/vllm-ascend) `mixkv/v0.35.0rc1` | 全 BF16、全 INT8、全 INT4、25/50/75% INT8 同实例混批、bf16/int8/int4 三档混批 |

两端必须用同一模型快照、同一 `--max-model-len`、同一 `gpu_memory_utilization`、同一并发。不要拿飞廉 0.26 的数字对比。

## 文件

由 `generate.py` 用固定种子 `910` 生成。改生成逻辑后重新跑该脚本。

| 文件 | 格式 | 用途 |
| --- | --- | --- |
| `custom-256.jsonl` / `custom-1024.jsonl` / `custom-2048.jsonl` | vLLM `--dataset-name custom`（`prompt`、`output_tokens`） | 长度分桶压测。`target_chars` 约为 256 / 1024 / 2048，不是 tokenizer 精确长度 |
| `sharegpt-like.json` | vLLM `--dataset-name sharegpt` | 合成多轮对话，替代完整 ShareGPT 下载 |
| `mixed-25.jsonl` / `mixed-50.jsonl` / `mixed-75.jsonl` | custom 字段 + `kv_cache_precision` | MixKV 同实例混批。精度交错排列，c>1 时同一 decode batch 会同时出现 bf16 与 int8。vanilla 的 `vllm bench serve` 会忽略该字段 |
| `mixed-3way.jsonl` | custom + `kv_cache_precision` | bf16 / int8 / int4 循环交错，测三档同 batch 混批 |
| `prefix-share.jsonl` | custom + 公共前缀 | 测共享前缀下的 KV 占用。当前 MixKV smoke 关了 prefix caching，先当「长公共上下文」负载 |
| `burst-schedule.jsonl` | custom + `arrival_ms` | 合成突发到达。本目录的 `run_mixed_bench.py --schedule` 使用 |
| `manifest.json` | 清单 | 条数与字段说明 |

`prompt` 是英文填充文本，只为凑长度，不是质量题。

## 1. 两端都能跑：`vllm bench serve`

对照端和 MixKV 端用**同一条** custom / ShareGPT 命令。MixKV 端启动时打开混批，但本命令不带 per-request 精度，因此 MixKV 侧是全 BF16，用来量混批开关的开销。

先起服务（示例，按机器改模型路径）：

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# 对照端：不要加 mixed_kv_cache_config
# MixKV 端：加上 --additional-config '{"mixed_kv_cache_config":{"enabled":true,"trace":false}}'
vllm serve "$MODEL_DIR" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
  --tensor-parallel-size 1 --max-model-len 4096 \
  --gpu-memory-utilization 0.5
```

再压测：

```bash
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --model "$MODEL_DIR" \
  --endpoint /v1/completions \
  --dataset-name custom \
  --dataset-path dataset/mixkv-perf/custom-1024.jsonl \
  --custom-output-len -1 \
  --skip-chat-template \
  --num-prompts 64 \
  --max-concurrency 4 \
  --ignore-eos \
  --save-result
```

ShareGPT 形状：

```bash
vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --model "$MODEL_DIR" \
  --dataset-name sharegpt \
  --dataset-path dataset/mixkv-perf/sharegpt-like.json \
  --num-prompts 48 \
  --max-concurrency 4 \
  --ignore-eos \
  --save-result
```

不需要本仓库数据时，也可用内置随机负载（两端各跑一遍）：

```bash
vllm bench serve --dataset-name random \
  --random-input-len 1024 --random-output-len 128 \
  --num-prompts 64 --max-concurrency 4 --ignore-eos
```

需要官方 ShareGPT 或 Mooncake 轨迹时自行下载，不要提交进 Git：

```bash
# ShareGPT（体积大）
wget -O /tmp/ShareGPT_V3_unfiltered_cleaned_split.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

# Mooncake conversation timed_trace
curl -L -o /tmp/conversation_trace.jsonl \
  https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl
vllm bench serve --dataset-name timed_trace --dataset-path /tmp/conversation_trace.jsonl \
  --self-timed --ignore-eos --num-prompts 100
```

## 2. MixKV 独有：同 batch 混精度

`vllm bench serve` 不会发送 `vllm_xargs`。混批对照用本目录客户端。

MixKV 服务需开启 `mixed_kv_cache_config.enabled`。对照端不要加 `--send-precision`（或加了也会被拒绝 / 忽略）。

```bash
# MixKV：50% INT8 与 50% BF16 同实例
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-50.jsonl \
  --base-url http://127.0.0.1:8000 \
  --model "$MODEL_DIR" \
  --concurrency 4 \
  --send-precision \
  --output /tmp/mixkv-mixed-50.json

# 对照端：同一文件、不发精度字段，全部走默认 BF16
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-50.jsonl \
  --base-url http://127.0.0.1:8000 \
  --model "$MODEL_DIR" \
  --concurrency 4 \
  --output /tmp/vanilla-mixed-50-as-bf16.json
```

全 INT8 / 全 BF16（仍用同一组 prompt）：

```bash
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-50.jsonl \
  --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" \
  --concurrency 4 --send-precision --precision-override int8

python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" \
  --concurrency 4 --send-precision --precision-override int4
```

按客户端并发（batch size）对照全 BF16 / INT8 / INT4 / 混批：

```bash
python dataset/mixkv-perf/run_batch_sweep.py \
  --dataset dataset/mixkv-perf/mixed-3way.jsonl \
  --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" \
  --batch-sizes 1,2,4,8,16 \
  --modes bf16,int8,int4,mixed \
  --send-precision \
  --output /tmp/mixkv-batch-sweep.json
```

突发到达：

```bash
python dataset/mixkv-perf/run_mixed_bench.py \
  --dataset dataset/mixkv-perf/burst-schedule.jsonl \
  --base-url http://127.0.0.1:8000 --model "$MODEL_DIR" \
  --concurrency 4 --send-precision --schedule
```

输出看 `ok`、`failed`、`ttft_seconds.p95`、`output_tokens_per_s`、`completed_requests_per_s`。混批是否真的发生，仍要用 MixKV worker trace（`mixed_kv_cache_config.trace=true`）核对同一 decode forward 里同时有 `bf16` 和 `int8`。

## 3. 建议对照顺序

1. 两端都跑 `custom-1024.jsonl` + `vllm bench serve`，concurrency 1 再 4。核对 MixKV 全 BF16 相对对照端没有明显回退。
2. MixKV 用 `mixed-50.jsonl --send-precision`，对照端用同一文件不发精度。比 P95、吞吐、失败数。
3. 提高 `--max-concurrency` 或 `--max-num-seqs` 直到对照端开始拒绝或超时，看 MixKV 50% INT8 能否多容纳请求（容量）。Qwen3.5-4B 是 hybrid 模型，packed 容量断言可能仍受页对齐限制，见 [实测记录](../../docs/资料/2026-12-26_mixkv-v0.35_910B实测.md)。
4. 再扫 `mixed-25` / `mixed-75` 和 `custom-2048.jsonl`。

## 重新生成

```bash
python dataset/mixkv-perf/generate.py
```
