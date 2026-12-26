# 评测数据

| 路径 | 用途 |
| --- | --- |
| `agent-baseline.jsonl` | 本地 24 题 Agent 回归（分类 / 检索 / 推理 / 读文件）。生成脚本 `generate_agent_baseline.py` |
| `smoke.jsonl` | 更短的接线冒烟集 |
| [`mixkv-perf/`](mixkv-perf/README.md) | **现行**引擎性能对照：MixKV 同 batch 混精度 vs 未实现混批的 vLLM 0.35 |

混精度是否更快，先跑 `mixkv-perf`，不要用 `agent-baseline` 的成功数当吞吐证据。Agent 成功率对照要等本栈 BF16 基线，见 [进度](../docs/进度.md)。
