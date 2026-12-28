# Harness 评测（不需要沙箱）

这一目录给 **Harness 成功率 / 质量诊断** 用。工具模拟和评分都在当前进程里完成，**不启动容器、不执行模型生成的代码、不改宿主机包**。当前 910B 环境可以跑。

需要隔离执行环境的 SWE / Terminal / AppWorld 在 [`../sandbox/`](../sandbox/README.md)，**现在不要跑**。

引擎吞吐对照仍在 [`../mixkv-perf/`](../mixkv-perf/README.md)。

## 文件

由 `generate.py`（种子 910）生成，全部带 `"sandbox": false`。

| 文件 | 对应选型 | 怎么判 |
| --- | --- | --- |
| `../agent-baseline.jsonl` | 本地 24 题（5/5 工程回归） | 既有 JiuwenSwarm / `evaluate.py`。`file_lookup` 只把 `fixture` 写到工作目录，不是容器沙箱 |
| `tau2-retail-offline.jsonl` | τ²-Bench Retail 的**离线接线子集** | 模型只输出 tool JSON；用 `expected_calls` 比对。不是官方 50 题模拟器 |
| `bfcl-offline.jsonl` | BFCL 多轮的**离线函数调用子集** | 同上。无外部 HTTP API |
| `ruler-niah.jsonl` | RULER 针状检索 | 答案与 `expected` 精确匹配。`kv_cache_precision` 按 bf16 / int8 / int4 循环 |
| `longbench-offline.jsonl` | LongBench 风格的长日志问答 | 精确匹配 ticket id。精度同样三档循环 |
| `official/tau2-retail-50.ids.json` | 官方 Retail 50 的 task id 冻结 | 要跑官方 τ² 需另装 `tau2-bench`，见 `official/FETCH.md` |
| `official/ACEBench.md` / `official/VitaBench.md` | ACEBench、VitaBench | 不需要沙箱；当前环境先用 BFCL 离线接线 |

这些离线子集用来在没有沙箱、没有官方模拟器时先把 MixKV 的 `kv_cache_precision` 接到 Harness 评分。官方全量成绩仍以 FETCH 后的原协议为准。

## 怎么跑

```bash
python dataset/harness/generate.py

python dataset/harness/run_offline_eval.py \
  --dataset dataset/harness/ruler-niah.jsonl \
  --base-url http://127.0.0.1:8000 \
  --model "$MODEL_DIR" \
  --send-precision \
  --output /tmp/ruler-niah.json
```

把 `--dataset` 换成 `bfcl-offline.jsonl`、`tau2-retail-offline.jsonl`、`longbench-offline.jsonl`。汇总同时给出 `completed`（请求完成数）和 `ok`（评分成功数）。`--concurrency` 是客户端并发；是否同一 decode batch 混精度以 worker trace 为准。

模型被要求在 tool 题里只输出 `{"name":"...","arguments":{...}}`。期望不调用工具的题只接受 `NO_CALL`；空串、无关文本和坏 JSON 都算评分失败。不要让它在当前环境 `exec` 这段 JSON。

## Pi Agent harness

先安装 Pi，再起精度代理。代理把 `/<precision>/v1` 转到 MixKV 服务，并写入 `vllm_xargs.kv_cache_precision`。

```bash
bash dataset/harness/install_pi.sh

python dataset/harness/kv_precision_proxy.py \
  --listen 127.0.0.1 --port 8001 \
  --upstream http://127.0.0.1:8000 \
  --served-model "$SERVED_MODEL"

python dataset/harness/run_pi_harness.py \
  --dataset dataset/harness/ruler-niah.jsonl \
  --model "$SERVED_MODEL" \
  --proxy-base http://127.0.0.1:8001 \
  --send-precision \
  --output /tmp/pi-ruler-niah.json
```

`run_pi_harness.py` 用 `pi --print --no-tools --offline` 跑同一套无沙箱题。Pi 非零退出、超时或空输出记 `completed=false`、`ok=false`，并保留部分 stdout / stderr。`--precision-override auto` 走 `/auto/v1`。完成数与成功数分开统计。INT4 需要配套 vLLM `08bdd90` 与 vLLM-Ascend `47d1bbb`，且 `mixed_kv_cache_config.enabled=true`。

本地 24 题仍走原来的 Agent 入口，不要用 `run_offline_eval.py` 评 `file_lookup` 的工具副作用。
