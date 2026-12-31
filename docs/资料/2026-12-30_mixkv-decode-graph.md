# 固定 16 并发混合 KV 解码图

2026-12-30，Ray 八卡，Qwen3.5-4B，910B1，CANN 9.1.1。沿用[上一轮环境](2026-12-30_mixkv-graphs-chunks.md)。以 worker 扩展显式启用，捕获从模型输入到最后一层隐藏状态的整次前向，包含 24 层 GDN 和 8 层完整注意力。嵌入准备、调度、预填充、采样和不符合条件的前向留在图外。保留 Ascend 对混合 KV 的 eager 配置校验，未修改通用图管理器或在线服务。

## 稳态结果

320 token 输入、64 输出、16 请求、8 GiB KV、8192 调度上限。权重与激活均为 BF16，同步调度，无前缀缓存，未开启 `VLLM_BATCH_INVARIANT`。混合批前 4 条 BF16、后 12 条 INT8。每进程剔除 4 token 预热和首个完整批次。组 63 保留后续 7 轮。吞吐包含预填充与解码，取整批输出 tok/s 的中位数。间隔为请求首末 token 时间差均值除以 63，再跨轮取中位数。[逐轮数据](2026-12-30_mixkv-decode-graph.jsonl)只保留数值汇总，状态验证单独运行。

| 组 63 | 吞吐中位数（范围） | 后续 token 间隔 ms | 混合图 / 该组 | 混合图胜出 | 每轮与混合图整段一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 混合图 | 601.08（560.29–609.34） | 21.59 | 100% | — | 16/16 |
| 混合 eager | 201.14（200.39–204.08） | 75.55 | 298.8% | 7/7 | 16/16 |
| 默认 BF16 解码图 | 439.25（436.63–439.87） | 32.17 | 136.8% | 7/7 | 12/16 |
| 相同压缩页布局、双头算子和回放路径，全 BF16 | 609.97（583.35–611.14） | 21.49 | 98.5% | 1/7 | 11/16 |

混合图每进程捕获一次，包含首个完整批次共回放 496 步，稳态每批回放 62 步。默认 BF16 使用引擎的 FULL_DECODE_ONLY，日志确认 ACL Graph 回放。同路径 BF16 每轮与默认 BF16 整段一致 13/16，算子和布局变化也会影响结果。相对默认图超过短序列 125% 目标，同路径未显示降低 KV 精度有独立吞吐优势。输入重复，进程在不同卡和不同时间执行，尚未轮换设备，未测 Agent 成功率。

早期组 61、62 在加强输入和 GDN 分组检查前保留 5 轮。混合图 597.98、混合 eager 206.30、默认 BF16 图 426.24、BF16 eager 204.14 tok/s。两轮结论方向一致，结果分开列示。

## 正确性与限制

- 固定 16 条纯解码请求，每条一个查询 token，压缩布局，长度至多 640，配比 4+12。对照开关允许全 BF16。在线变更比例、跨页图与 16K/32K 图均未实现。
- 前两个符合条件的步骤先用 eager 预热。每步把嵌入、位置、三组 GDN 的卷积与递归状态索引及长度、每条请求的 KV 精度与地址复制到固定缓冲。只有 8 层注意力均走目标算子才接受捕获。跨批复用假定单引擎权重和缓存池不重新分配。捕获期间遇到异常直接报错，避免重复执行有状态更新。
- 单独运行 8 token 输出验证。分组精度和交错精度分别覆盖 6、12 个回放步。每步在全部层提取本次写入的 K/V 行、活动卷积和递归状态，计算字节摘要与各自 eager 对照，全部一致。另有每进程两个预热步骤参与核对。校验拷贝耗时不计入吞吐。该核对未覆盖全部 64 token 内部状态。
- 634 输入、12 输出，跨 640 边界时累计回放 3 步，其余 17 步 eager，两批均有 16/16 输出与 eager 一致。12 并发负例累计 14 步都走 eager。性能比较工具要求实际有回放，防止把全程回退的结果当作图性能。

## 版本和复现

vLLM `mixkv/v0.35.0-int4@08bdd90`，按[双头实验](2026-12-30_mixkv-graphs-chunks.md)准备 Ascend `codex/gqa55@918e29b`，应用[增量补丁](../../patches/ascend-918e29b-mixed-decode-graph.patch)得到 `codex/mixed-graph61@b40eb12`。MixPrecision mixkv/steady-bf16 `de0583b` 保存补丁、[入口](../../dataset/mixkv-perf/run_budget.py)和[对照工具](../../dataset/mixkv-perf/check_decode_graph.py)。本轮提交均未推送。

以下在已激活的 CANN 与模型环境中运行。GRAPH 指向新 Ascend 源码，M 指向模型。每条命令使用独立进程。日志包含输出 token，留在本机。省略 `--mixed-graph` 即回退。

```bash
export PYTHONPATH="$GRAPH:$PYTHONPATH" MIXKV_EXPERIMENT_ND=1 MIXKV_ROW_IO=1
bench=(python dataset/mixkv-perf/run_budget.py --model "$M" --metrics)
run=("${bench[@]}" --repeats 8)
"${run[@]}" --mode packed --mixed-graph > mixed.log
"${run[@]}" --mode packed > eager.log
"${run[@]}" --mode packed --mixed-graph --packed-bf16 > matched.log
"${run[@]}" --mode bf16 --graph > default.log
check=(python dataset/mixkv-perf/check_decode_graph.py)
for ref in eager matched default; do
  "${check[@]}" mixed.log "$ref.log"
done
audit=("${bench[@]}" --mode packed --interleave --tokens 8 --repeats 2 --audit-state)
"${audit[@]}" --mixed-graph > graph-state.log
"${audit[@]}" > eager-state.log
"${check[@]}" graph-state.log eager-state.log
```
