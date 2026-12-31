# 分块预填充、图回放与稳态性能归因

2026-12-30，Ray 调度 8 张 910B1，每进程独占一张卡。沿用[上一轮环境](2026-12-30_mixkv-prefill-load.md)，Qwen3.5-4B，CANN 9.1.1，BF16 权重和激活，未启用 `VLLM_BATCH_INVARIANT`。每批 16 条请求生成 64 token，混合组前 4 条使用 BF16 KV、后 12 条使用压缩 INT8 KV。贪心、同步调度、无前缀复用，输入为重复的固定窗口。

所有整模进程先丢弃 4 token 预热和首个完整批次。长序列和 NPU 事件各保留 3 轮，其他整模实验各保留 4 轮。指标为输出 token 数除以含排队、预填充和解码的生成墙钟时间，单位 tok/s，跨轮取中位数。不同进程运行于不同卡或不同时段，未轮换。本轮共 64 批稳态整模样本。各轮使用相同输入，整段一致仅指输出 token 序列与同轮 BF16 完全相同，未测 Agent 任务成功率或端到端时间。[逐轮数据及算子汇总](2026-12-30_mixkv-graphs-chunks.jsonl)不含预热和首批。

## 调度上限影响相对收益

组 55、56、58 使用 Ascend `codex/page46@30b8ca1`，KV 预算 36 GiB。上限为每次调度可处理的 token 总数，解码请求也消耗预算。8K 行引用[前次 4 轮对照](2026-12-30_mixkv-prefill-load.jsonl)，独立列示。

| 输入 | 调度上限 | BF16 | 混合 | 相对 BF16 | 混合胜出 | 每轮整段一致 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K | 4K | 47.04 | 55.35 | 117.6% | 3/3 | 15/16 |
| 16K | 8K | 52.58 | 57.46 | 109.3% | 4/4 | 16/16 |
| 16K | 16K | 55.79 | 57.98 | 103.9% | 3/3 | 16/16 |
| 32K | 4K | 25.08 | 29.16 | 116.3% | 3/3 | 16/16 |
| 32K | 8K | 28.29 | 30.30 | 107.1% | 4/4 | 16/16 |
| 32K | 16K | 30.18 | 30.97 | 102.6% | 3/3 | 16/16 |
| 32K | 32K | 31.43 | 31.46 | 100.1% | 2/3 | 16/16 |

4K 上限时，16K 和 32K 的相对收益最高，分别为 17.6% 和 16.3%，但此时两组绝对吞吐均较低。按各自已测最快配置，16K 选 16K 上限，混合提升 3.9%。32K 选 32K 上限，差距仅 0.1%，落在轮间波动内。不能将分块带来的差异全归因于 KV 格式。

## 短序列与图模式

320 输入，KV 预算 8 GiB。短序列对照使用 Ascend `codex/fuse46@9b5bfba` 或在其上叠加双头补丁的 `codex/gqa55@918e29b`。三类图实验各有不同的捕获范围。

- 组 55 的全 BF16 整模启用 `FULL_DECODE_ONLY`，日志确认 ACL Graph 回放。稳态为 437.06（435.82–437.20），与组 56 全 BF16 eager 的 204.54 相比约 2.14 倍，4 轮每轮均有 16/16 整段一致。编译和图回放同时变化，无法分离两者的贡献。混合 KV 在 `core/mixed_kv_scheduler.py` 要求 eager，图模式在配置校验时退出。没有可直接比较的混合整模图结果。
- 组 56 的双头融合将相邻两个查询头放在同一 Triton 程序内，复用 K/V，分别做在线 softmax。整模 eager 为 197.39，达到 BF16 的 96.5%，胜出 1/4，每轮 12/16 整段一致，暂不采用。
- 组 59 只捕获 32 层稠密 MLP，保留 eager 的注意力与状态更新。BF16 为 201.32，双头混合为 211.60，相对值 105.1%。每轮各回放 1984 次，与各自 eager 输出均为 16/16 整段一致。混合对 BF16 胜出 3/4 轮，每轮整段一致 12/16。混合逐轮为 203.80、210.61、212.59、216.31，有上升趋势，需更长复测。
- 组 56、60 在双头单层捕获后更新 Q、K、V 和页描述符，长度从 320 改为 321、337、383，输出与缓存均逐字节匹配 eager。固定在 383 计时，每轮 50 步，丢弃首轮取随后 5 轮中位数。两次 eager / 回放分别为 238.08 / 241.97 和 238.46 / 243.77 µs，未观察到提速。

## 解码阶段归因

组 55、57 使用单头实现。在同一批内取去除两端后 62 个满批解码步的平均调用时间，再跨轮取中位数，单位 ms。Host 使用 Python 前后钩子，NPU 使用当前流事件，整批结束后同步。各项是全部层在一个解码步内对应模块的累计时间，层栈还含归一化和残差等开销。

| 采样方式 | KV | 层栈 | GDN 线性注意力 | 完整注意力 | MLP |
| --- | --- | ---: | ---: | ---: | ---: |
| Host | BF16 | 70.14 | 37.84 | 11.85 | 9.57 |
| Host | 混合 | 68.12 | 36.98 | 11.40 | 9.18 |
| NPU 事件 | BF16 | 89.66 | 38.44 | 23.11 | 12.05 |
| NPU 事件 | 混合 | 86.79 | 40.60 | 12.93 | 13.17 |

Host 时间可能包含阻塞，流事件也可能包含等待提交的空闲时间。事件插桩使 BF16 吞吐降至 155.07，说明测量扰动明显。不可直接相减求 Host 空隙，也不能将模块占比当作纯算子耗时占比。两种采样都显示 GDN 调用区间长于完整注意力。后续优先研究固定形状下 GDN 状态和 KV 描述符更新，验证跨步状态一致后再扩大图覆盖范围。

## 单层实验

组 55 在同一卡上依次运行两个版本的 `benchmarks/nd_short_compare.py`，每轮 20 步，丢弃首轮后取 4 轮中位数。16 × 320 时单头、双头分别为 260.98 和 206.16 µs，混合长度 1、7、8、319、320、321、639、640 时为 155.56 和 145.28 µs。两个版本分别与合并写回加 FIA 比较，写回逐字节相同，输出相对 L2 分别约为 0.231% 和 0.154%（按长度组）。

组 60 的 Triton INT8 分页预填充用打乱的 320 token 物理页、每通道缩放、因果掩码、分块反量化和 FP32 在线归一化。每次只处理一个请求，计时包含页读取，不含 KV 写入。参照组按逻辑位置取回全部 KV，转 BF16 后调用 FIA。64×64 编译时超出片上缓冲容量，改用 16×16 和 32×32。各轮交替顺序，每轮 5 步，丢弃首轮后保留 4 轮。

| 查询 / 总长度 | 16×16 直接读取 / 还原加 FIA（ms） | 32×32 直接读取 / 还原加 FIA（ms） |
| --- | ---: | ---: |
| 128 / 512 | 1.153 / 0.381 | 0.315 / 0.354 |
| 512 / 16K | 151.295 / 0.959 | 37.540 / 0.956 |
| 512 / 32K | 304.480 / 1.858 | 75.874 / 1.856 |

各组输出的相对 L2 均低于 0.23%。长序列下 32×32 仍约为对照耗时的 39–41 倍，暂不接入整模。

## 版本与复现

MixPrecision mixkv/steady-bf16 `aedfd2a` 包含[计时入口](../../dataset/mixkv-perf/run_budget.py)、[Ray 驱动](../../dataset/mixkv-perf/ray_budget.py)、[双头补丁](../../patches/ascend-9b5bfba-pair-heads.patch)、[局部图](../../dataset/mixkv-perf/probe_short_graph.py)与[分页探针](../../dataset/mixkv-perf/probe_paged_prefill.py)。vLLM 为 `mixkv/v0.35.0-int4@08bdd90`，Ascend 按[前次补丁顺序](2026-12-30_mixkv-prefill-load.md)准备 PAGE、ONE 和在 ONE 上应用双头补丁得到的 PAIR。本轮提交均未推送。

实测由 Ray 逐进程传递参数，以下为相应复现方式。SETUP 准备 CANN 和基线环境，M 指向模型。Ray 对照会直接剔除前两批，单进程入口的 RESULT 只统计 run ≥ 1，HOST、EVENT 各排除首条记录。整模图仅对 BF16 启用。

```bash
bench=(python dataset/mixkv-perf/ray_budget.py --model "$M" --env-file "$SETUP")
for chunk in 4096 16384 32768; do
  "${bench[@]}" --native-root "$PAGE" --plan steady-long --chunk "$chunk" --repeats 4
done
"${bench[@]}" --native-root "$PAIR" --plan steady-short --repeats 5
"${bench[@]}" --native-root "$PAIR" --plan steady-short --repeats 5 --mlp-graph

source "$SETUP"
export MIXKV_EXPERIMENT_ND=1 MIXKV_ROW_IO=1
single=(python dataset/mixkv-perf/run_budget.py --model "$M" --metrics)
PYTHONPATH="$ONE:$PYTHONPATH" "${single[@]}" --mode bf16 --graph --repeats 5
for mode in bf16 packed; do
  PYTHONPATH="$ONE:$PYTHONPATH" "${single[@]}" --mode "$mode" --host-profile --repeats 5
  PYTHONPATH="$ONE:$PYTHONPATH" "${single[@]}" --mode "$mode" --event-profile --repeats 4
done
PYTHONPATH="$PAIR:$PYTHONPATH" python dataset/mixkv-perf/probe_short_graph.py
for tile in 16 32; do
  python dataset/mixkv-perf/probe_paged_prefill.py --tile "$tile"
done
```

32K 上限只实测 32K 输入，Ray 复现命令额外覆盖 16K 输入。移除图和采样参数可回到 eager，分块默认 8192，切回 ONE 可撤销双头融合。
