# 数据说明

默认 smoke.jsonl 共 48 条。前 12 条源于本仓库，另存为 original12.jsonl。其余 36 条是自编中文联调题，生成过程见 build.py，固定随机种子 20261221。没有复制官方题库，也没有采用官方评分器。以下链接用于追溯任务形式，当前环境未在线核对原文。

|任务|数量|参考及差异|
|---|---:|---|
|classify / lookup|6 + 6|原运维分类、工单检索|
|niah|6|[RULER](https://arxiv.org/abs/2404.06654) 的单键检索思路，从 16、48、96 条记录找编码|
|variable_tracking|6|同篇论文的变量追踪思路，追溯 2 至 7 次赋值，含干扰变量|
|classify / threshold|12|自设计。复用检索题上下文做阈值分类，让低精度池也处理较长输入|
|arithmetic|6|[GSM8K](https://arxiv.org/abs/2110.14168) 风格多步算术，改为中文、整数短答|
|mcq|6|[MMLU](https://arxiv.org/abs/2009.03300) 风格跨学科四选一，中文零样本|

本地混合精度调研中 NestMSQ 的表 3 引用了 GSM8K、MMLU 等评测，另有 [SGLang KV 量化评测](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx) 的 GSM8K 记录。此处只借鉴任务类型。不要把本集合的匹配率当作官方基准分数。4096 是服务上限，实际输入长度以平台 tokenizer 返回的 prompt_tokens 为准。

代码对去首尾空白后的答案做精确匹配。仅 low + classify 走 KV4，其余走 KV8。默认预期 18 / 30。所有题都要求短答，不能据此推断长推理、多轮工具调用或生产并发收益。
