# 长序列混合 KV 跨页解码图

2026-12-30，8 × 910B1，Ray 每个进程独占一张卡，Qwen3.5-4B，CANN 9.1.1。沿用[单页图](2026-12-30_mixkv-decode-graph.md)的同步调度、BF16 权重与激活及无前缀复用配置。未启用 `VLLM_BATCH_INVARIANT`。混合组前四分之一请求使用 BF16 KV，其他使用 INT8 KV。每个进程剔除 4 token 预热和首个完整批次，保留随后 3 轮，表中为包含预填充和解码的整批输出 tok/s 中位数。固定输入、固定请求数，未轮换设备，未测 Agent 任务成功率。

## 回放实现

- 在独立 worker 扩展里捕获模型前向，保留引擎的 eager 配置要求。仅对纯解码、每条一个查询 token、最大长度超过 640 且不超过 65536 的指定批次启用跨页图。每个进程只捕获一种批次和精度排列。形状、精度排列或 GDN 分组变化时回退。单页图仍由原开关控制。
- 在固定地址更新输入、位置和三组 GDN 元数据。按当前逻辑页重新计算 BF16 与 INT8 两组的物理写入地址和分块页表。每个 640 token 逻辑页映射到两个 320 行 BF16 子页或五个 128 行 INT8 子页。为每层 FIA 注册可更新任务，回放时通过更新流传入当前的逐请求长度。每批的前向次数包括预填充、混排、满批解码和尾批。
- 状态核对独立于吞吐实验。16 请求交错精度，1276 输入和 10 输出核对 6 步，其中回放 4 步。另以 1272 输入、16 输出核对 12 步，其中回放 10 步，长度从 1273–1276 增至 1284–1287，跨过 1280。全部活动写入行的 K/V、卷积与递归状态摘要和整段输出均与混合 eager 一致。长序列的正式计时仅比较输出和计数器。

## 8 和 16 并发

每请求输出 64 token，调度上限与输入长度相同。默认 BF16 图使用引擎的 FULL_DECODE_ONLY。同路径 BF16 采用本轮压缩页分配和回放逻辑，全部请求使用 BF16 KV。下表中空项未纳入比较，回放数与 eager 数均为混合组每个稳态批次的实际前向次数。

| 输入 | 请求 | KV GiB | 混合图 | 混合 eager | 默认 BF16 图 | 同路径 BF16 图 | 回放 / eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 16 | 36 | 65.55 | 57.21 | 56.98 | 65.97 | 47 / 33 |
| 32K | 16 | 36 | 33.30 | 31.29 | — | — | 47 / 33 |
| 32K | 16 | 34 | 33.22 | — | 32.05 | — | 47 / 33 |
| 32K | 8 | 28 | 32.18 | 26.92 | 29.10 | 32.47 | 55 / 17 |

16K 混合图较默认 BF16 图快 15.0%，同路径下慢 0.6%。32K 在 34 GiB 下比默认 BF16 图快 3.6%，在 28 GiB、8 请求同路径下慢 0.9%。混合图与混合 eager 在已配对组逐 token 一致。16K 同路径 BF16 与混合每轮 15/16 整段一致。绝对收益包含后端和图实现差异。

32K、16 请求实验中，默认 BF16 图在 36 GiB 预算下首次生成时显存不足，同路径 BF16 回放为零。另测 28 GiB 下 16 请求，此时混合也没有回放，实际为 28.04 tok/s，混合 eager 为 27.83 tok/s。此类回退单独记入[数据](2026-12-30_mixkv-paged-graph.jsonl)，不作为图提速证据。数据中 fast 表示请求混合图，packedbf 表示请求同路径 BF16 图，是否回放以 replays 为准。graphbf 为默认 BF16 图，eager 为混合 eager，二者没有扩展的回放计数器。

## 24 和 32 并发

24 请求采用 6 BF16 + 18 INT8，32 请求采用 8 BF16 + 24 INT8。每卡缓存预算固定 36 GiB，调度上限固定 16384 token。16K 输入生成 64 token，32K 输入生成 96 token，后者给分块预填充完成后留出满批解码时间。各行仅在同一工作负载内比较，缓存预算不含模型、工作区和图的显存。

| 输入 | 并发 | 混合图 | 混合 eager | 默认 BF16 图 | 同路径 BF16 图 | 相对默认 | 相对同路径 | 回放 / eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 24 | 66.35 | 61.54 | 62.70 | 67.48 | +5.8% | −1.7% | 39 / 49 |
| 16K | 32 | 67.66 | 64.67 | 65.75 | 68.24 | +2.9% | −0.8% | 31 / 65 |
| 32K | 24 | 46.26 | 44.55 | 44.84 | 46.81 | +3.2% | −1.2% | 48 / 96 |
| 32K | 32 | 46.86 | 46.34 | 46.49 | 47.40 | +0.8% | −1.1% | 32 / 128 |

- 四组混合图比混合 eager 分别快 7.8%、4.6%、3.8%、1.1%，三轮输出逐 token 一致。同路径 BF16 图在四组的每轮均略快于混合图，当前数据支持图回放带来收益。尚未观察到降低 KV 精度的独立吞吐收益。每组仅测三轮，设备未轮换，小幅差距需复测。
- 16K 的 24/32 并发下，混合图与默认 BF16 图每轮分别有 23/24、29/32 条整段输出一致，与同路径 BF16 图分别有 24/24、30/32 条一致。32K 两档与两种 BF16 图均完全一致。固定输入的输出比对不能代替任务质量验收。
- 32K、32 并发下，满批解码只占前向次数的 20%。每轮先按请求取平均，再对三轮取中位数，混合图的排队、调度至首 token、首至末 token 分别为 27.50、2.64、32.30 秒，默认 BF16 图为 26.32、2.51、33.57 秒，同路径 BF16 图为 27.32、2.61、31.82 秒。各请求时间重叠，不能相加推算整批吞吐。后续优先核查分块预填充和非满批解码开销。
- 数据文件中 group 69 为本节实验，fast_ratio 为混合图吞吐中位数除以所在行吞吐中位数。每轮分阶段耗时以毫秒记录。四组共 48 个稳态批次均无抢占。

32 并发另测交错排列、1272 输入、14 输出，紧凑 GDN 混合图与原布局混合 eager 的 32 条输出全部一致。核对了 10 步活动写入行的 K/V、卷积和递归状态，其中 8 步使用图回放。最短与最长序列由 1273–1276 增至 1282–1285，覆盖 1280 的换页边界。

## 版本与复现

vLLM `mixkv/v0.35.0-int4@08bdd90`，在[单页图](2026-12-30_mixkv-decode-graph.md)的 Ascend `codex/mixed-graph61@b40eb12` 上应用[跨页图补丁](../../patches/ascend-b40eb12-paged-decode-graph.patch)，得到 `codex/paged-graph64@b969b22`。MixPrecision mixkv/steady-bf16 `d93bcf6` 提供[计时入口](../../dataset/mixkv-perf/run_budget.py)和[回放检查](../../dataset/mixkv-perf/check_decode_graph.py)。本轮提交均未推送。

24 和 32 并发的压缩页实验在跨页图上叠加[紧凑 GDN 补丁](../../patches/ascend-b969b22-compact-gdn.patch)，对应 Ascend `codex/compact69@9bec33b` 和 MixPrecision mixkv/steady-bf16 `1498522`，均未推送。默认 BF16 图对照保留 Ascend `b40eb12`。紧凑布局按请求槽给三个 GDN 组分配独立的状态行，另保留第零行。24 和 32 并发分别预留 73 和 97 行，剩余预算用于注意力页与地址表。新请求清空对应行，活跃请求重排时沿用原索引。仅用于同步 TP1、固定预算、无前缀复用、无推测解码的离线实验。取消 `MIXKV_COMPACT_GDN` 可恢复旧分配。

以下命令在已激活 CANN 和实验环境的独立进程中运行。M 为模型，GRAPH 为实验后端源码。每条命令各用一张卡。运行日志包含生成的 token 和内部状态摘要，不提交到仓库。检查工具会拒绝未回放的对照组。

```bash
export PYTHONPATH="$GRAPH:$PYTHONPATH" MIXKV_EXPERIMENT_ND=1 MIXKV_ROW_IO=1
run=(python dataset/mixkv-perf/run_budget.py --model "$M" --metrics)
args=(--batch 16 --length 16384 --chunk 16384 --tokens 64 --mib 36864 --repeats 4)
"${run[@]}" "${args[@]}" --mode packed --mixed-graph --paged-graph > mixed.log
"${run[@]}" "${args[@]}" --mode packed --mixed-graph --paged-graph --packed-bf16 > matched.log
"${run[@]}" "${args[@]}" --mode packed > eager.log
"${run[@]}" "${args[@]}" --mode bf16 --graph > default.log
for ref in matched eager default; do
  python dataset/mixkv-perf/check_decode_graph.py mixed.log "$ref.log"
done
```

高并发组以 32 请求、32K 输入为例，16K 时改用 64 输出。BASE 为默认 BF16 对照源码，GRAPH 为叠加紧凑补丁的源码。状态核对的 eager 参考使用原始 GDN 布局。

```bash
unset MIXKV_COMPACT_GDN
args=(--batch 32 --length 32768 --chunk 16384 --tokens 96 --mib 36864 --repeats 4)
PYTHONPATH="$BASE:$PYTHONPATH" "${run[@]}" "${args[@]}" --mode bf16 --graph > default.log
audit=(--batch 32 --length 1272 --chunk 16384 --tokens 14 --mib 8192 --repeats 1 --mode packed --interleave --audit-state --paged-graph)
"${run[@]}" "${audit[@]}" > ref.log
export MIXKV_COMPACT_GDN=1
"${run[@]}" "${audit[@]}" --mixed-graph > audit.log
python dataset/mixkv-perf/check_decode_graph.py audit.log ref.log
"${run[@]}" "${args[@]}" --mode packed --mixed-graph --paged-graph > mixed.log
"${run[@]}" "${args[@]}" --mode packed --mixed-graph --paged-graph --packed-bf16 > matched.log
"${run[@]}" "${args[@]}" --mode packed > eager.log
for ref in matched eager default; do
  python dataset/mixkv-perf/check_decode_graph.py mixed.log "$ref.log"
done
unset MIXKV_COMPACT_GDN
```
