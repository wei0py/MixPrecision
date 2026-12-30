# MixKV 新版评测包

本目录是增量加入的 8B / 长上下文评测工具，不替换 [`../mixkv-perf/`](../mixkv-perf/README.md) 的原有 fixture 和脚本。

| 入口 | 用途 |
| --- | --- |
| [`run_kv_eval.py`](run_kv_eval.py) | 精确 token 长度、并发与定时到达流、前缀、联合 SLO、引擎指标 |
| [`compare_kv.py`](compare_kv.py) | 同配置、同请求和任务 ID 配对比较 |
| [`client.py`](client.py) | 新包自己的流式客户端。精确 token ID 走 `/v1/completions` |
| [`../run_eval.py`](../run_eval.py) | `--suite legacy` 跑老测试，`--suite kv-eval` 跑本包 |

口径、B0–B4 对照和晋级条件见 [评测指南](../../docs/kv-evaluation.md)。当前 8B 尚无实机结果。
