# SWE-bench Pro V2（需要沙箱）

当前环境：**不能跑。** 官方协议是 `linux/amd64`，Agent 与 verifier 分沙箱。

```bash
# 只在沙箱 runner 执行
git clone --depth 1 https://github.com/scaleapi/SWE-bench_Pro-os
# 见仓库 v2/ 与 GATE.md。Release gate：参考 patch 642/642，空 patch 0/642。
```

先确认 runner 能过官方 gate，再决定 35B 或 4B 小样。不要把 Pro 任务镜像拷进本 Git 仓库。
