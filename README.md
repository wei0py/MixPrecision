# MixPrecision

将 Agent harness 与混合精度推理结合。Harness 根据任务难度选择推理精度：简单任务用较低精度，复杂任务用较高精度。以全高精度为基线，在任务成功率下降可控的前提下，缩短 Agent 任务的平均端到端耗时，计入全部模型请求和工具调用。

现行推理栈是 [wei0py/vllm](https://github.com/wei0py/vllm) `mixkv/v0.35.0` 与 [wei0py/vllm-ascend](https://github.com/wei0py/vllm-ascend) `mixkv/v0.35.0rc1`。Harness 通过 `kv_cache_precision` / `vllm_xargs` 请求精度。

## 去哪里看

| 内容 | 位置 |
| --- | --- |
| 现行任务、基线、状态、下一步和阻塞项 | [docs/进度.md](docs/进度.md) |
| 原始 vLLM 与当前方向的性能对照 | [docs/性能对照.md](docs/性能对照.md) |
| 代码、文档、数据放在哪个仓库和提交 | [docs/项目总索引.md](docs/项目总索引.md) |
| Agent 工作规则 | [AGENTS.md](AGENTS.md) |
| 评测数据 | [dataset/README.md](dataset/README.md) |
| 飞廉 0.26 / CANN 9.1 冻结进度 | [docs/归档-飞廉0.26进度.md](docs/归档-飞廉0.26进度.md) |
