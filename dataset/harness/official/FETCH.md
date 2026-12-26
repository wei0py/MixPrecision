# 拉取官方 Harness 语料（可选，仍不需要沙箱）

离线子集已经能在当前环境评分。要和公开榜对齐时，把官方数据放到 `dataset/harness/vendor/`（该目录已 gitignore）。

```bash
mkdir -p dataset/harness/vendor
git clone --depth 1 https://github.com/sierra-research/tau2-bench dataset/harness/vendor/tau2-bench
# Retail 50 ids: dataset/harness/official/tau2-retail-50.ids.json
# 用 tau2 自带模拟器跑，不要在 NPU 节点上起 Docker。

git clone --depth 1 https://github.com/ShishirPatil/gorilla dataset/harness/vendor/gorilla
# BFCL 在 berkeley-function-call-leaderboard/。只用其可离线执行、无搜索依赖的子集。

git clone --depth 1 https://github.com/NVIDIA/RULER dataset/harness/vendor/RULER
git clone --depth 1 https://github.com/THUDM/LongBench dataset/harness/vendor/LongBench
```

官方 τ² 需要用户模拟器和领域数据库，但仍是进程内模拟，**不是** `dataset/sandbox`。当前环境若只装了 vLLM、没有 tau2 依赖，继续用 `tau2-retail-offline.jsonl`。
