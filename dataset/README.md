# 评测数据

按执行环境分栏。当前 910B **没有沙箱**，只跑不需要沙箱的条目。原 `mixkv-perf` 测试保留；新版 8B 评测在 `mixkv-eval`，用 `run_eval.py --suite` 选择。

| 路径 | 需要沙箱 | 用途 |
| --- | --- | --- |
| [`mixkv-perf/`](mixkv-perf/README.md) | 否 | 原有引擎吞吐：MixKV 同 batch 混精度 vs 未实现混批。并发扫描默认含 c24 / c32 |
| [`mixkv-eval/`](mixkv-eval/README.md) | 否 | 增量加入的 8B / 长上下文评测。不替换 `mixkv-perf`。用 [`run_eval.py --suite`](run_eval.py) 选择老测试或新版测试 |
| [`harness/`](harness/README.md) | 否 | Harness 质量：τ² Retail 离线、BFCL 离线、RULER / LongBench 风格检索。可用 OpenAI 客户端或 Pi Agent。工具 mock 在当前进程 |
| `agent-baseline.jsonl` / `smoke.jsonl` | 否 | 已有 24 题与冒烟集；`file_lookup` 只用目录内 fixture，不是容器 |
| [`sandbox/`](sandbox/README.md) | **是** | SWE-bench Verified / Pro V2、Terminal-Bench、AppWorld、Claw-Eval。WebArena / OSWorld 本期不做。**当前环境不要跑** |

混精度是否更快，先跑 `mixkv-perf`，不要用 `agent-baseline` 的成功数当吞吐证据。Agent 成功率对照要等本栈 BF16 基线，见 [进度](../docs/进度.md)。

官方 τ² / BFCL / RULER 全量可选拉到 `harness/vendor/`（gitignore）。SWE 等题目正文不要提交进 Git。
