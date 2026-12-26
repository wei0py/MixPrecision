# 沙箱赛道（当前环境不能跑）

选型报告里「写代码、跑命令、跨应用」的基准需要**独立、可重置的执行环境**（容器或 VM）。当前 MixKV 910B 环境没有沙箱，**不要在本机 clone 业务仓、不要跑 pytest、不要让模型执行生成的 patch**。

| 基准 | 选型 | 状态 |
| --- | --- | --- |
| SWE-bench Verified | 4/5 兼容与回归 | 冻结拉取说明；未下载实例 |
| SWE-bench Pro V2 | 4/5 代码留出 | 同上，且官方要求 `linux/amd64` |
| Terminal-Bench | 3/5 | 需要 per-task 容器 |
| AppWorld | 4/5 跨应用 | 需要独立应用实例 |
| Claw-Eval | 3/5 | 需要 mock services + 权限边界 |
| WebArena / OSWorld | 2/5、1/5 | 本期不做，只留 FETCH 说明 |

NPU 节点只提供推理 HTTP。等有独立 x86-64 runner 之后，再按各子目录的 `FETCH.md` 拉数据，用官方 Harness 把模型端点指到 MixKV。参考 patch / 空 patch 的评分连通性也在那台 runner 上做，不在 910B 上做。

本目录不包含题目正文或仓库快照。
