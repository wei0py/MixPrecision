# VitaBench（不需要沙箱，官方语料可选）

外卖 / 到店 / 出行模拟 API。进程内模拟，**不是** `dataset/sandbox`。当前环境不要当主闭环；业务扩展时：

```bash
git clone --depth 1 https://github.com/meituan-longcat/vitabench dataset/harness/vendor/vitabench
```

选型为 4/5 业务扩展。先单域，固定模拟用户和 rubric。裁判模型的波动与费用单独记。
