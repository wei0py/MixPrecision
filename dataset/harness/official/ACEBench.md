# ACEBench（不需要沙箱，官方语料可选）

中英工具调用。进程内模拟，**不是** `dataset/sandbox`。当前环境可先用 `bfcl-offline.jsonl` 接线；要对齐公开榜时：

```bash
git clone --depth 1 https://github.com/chenchen0103/ACEBench dataset/harness/vendor/ACEBench
```

选型为 3/5。日常回归优先 BFCL 离线子集，避免同时维护两套工具接口。
