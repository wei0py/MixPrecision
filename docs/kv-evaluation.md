# MixKV 方案评测与对比

更新于 2026-12-30。先在 Qwen3-8B 的标准 GQA 上定位收益，再用 Qwen3.5-4B 做回归、27B TP4 做部署验证。每个模型、TP 和硬件预算单独建表。当前 8B 尚无实测。

## 第一轮先跑什么

1. 用原生 BF16 建立 B0，跑短请求和 4k 精确长度对照，确认服务支持流式接口。权重、激活和 KV 均为 BF16。单卡装不下时重新建 TP2 整组对照。
2. 用 B0 长请求逐步提高并发，找到排队、抢占和首次达不到 SLO 的位置。把该组负载固定下来，所有候选复用同一到达流。
3. 依次建立 B1、B2，独立验证 8B 校准、分片、层数、实际读写和输出，再测 B3、B4。4B 校准文件不能复用。INT4 和动态策略只在后端支持时测。
4. 先做服务筛选，再用任务成功率与端到端耗时作最终决策。压测流量不参与质量评分。

| 组别 | 服务配置 | 客户端 policy | 比较目的 |
| --- | --- | --- | --- |
| B0 | 原生 BF16，关闭 MixKV，使用部署可用的最优图、前缀缓存和调度配置 | native | 最终服务基线 |
| B1 | 原生 BF16，关闭前缀缓存和异步调度，其余与 B0 相同 | native | 与 B0 比兼容代价，可再分别只关一个开关 |
| B2 | MixKV BF16，和 B1 同图模式与限制 | bf16 | 与 B1 比框架成本 |
| B3 | 固定 INT8，eager 与图分开记录，INT4 另列 | int8 或 int4 | 同模式比较精度，同精度比较图收益 |
| B4 | 保持相同资源预算，按已验证策略选择精度 | auto 或真实 Harness | 对 B0 和最佳质量达标的固定精度分别比较 |

`mixed` 是交替 BF16/INT8 的合成混批。`auto` 只请求后端策略。两者都不能代表 Harness 难度策略。客户端不会修改服务端配置。B0、B1 不发精度扩展字段。保留服务启动参数与源码 SHA，核对实际模型、权重、预算、图捕获、各 rank 执行格式和回退原因。单独取 trace，计时关闭 trace、profiler 和额外校验。

## 使用方式

在仓库或工具包根目录运行。客户端只使用 Python 3.9+ 标准库。先启动待测 vLLM 服务，使用 `/v1/models` 返回的别名。URL 不带 `/v1`。服务须提供 `/tokenize` 和流式 `/v1/completions`。以下为 Bash 示例，按实填写四项环境信息。可先用 dry-run 查看矩阵，预览不访问服务。

```bash
perf=dataset/mixkv-perf
out=runtime/qwen3-8b
common=(--model Qwen3-8B --snapshot "${SNAPSHOT:?model revision}" \
  --hardware "${HARDWARE:?device group and memory budget}" --tp 1 \
  --build "${BUILD:?vLLM and Ascend commits and CANN}" --max-model-len 17408 \
  --base-url "${BASE_URL:-http://127.0.0.1:8000}" --ttft 2 --tpot 0.1)

# 先预览，再去掉 --dry-run。服务端 max-model-len 须与声明一致。
python3 "$perf/run_kv_eval.py" "${common[@]}" --tag B0 --policy native \
  --config "${CONFIG:?actual server flags}" --contexts 256,4096 \
  --concurrency 1,4 --count 16 --output "$out/B0-screen.json" --dry-run
```

每次换服务后，更新 CONFIG、组名、policy 和输出名。若构建发生变化，重新设置 common。快照、硬件、构建与开关是人工登记字段，不能包含密钥或私人路径。记录格式示例为 `910B4-groupA-32GiB-budget0.85`、`vllmSHA/ascendSHA/CANNversion`、`graph=FULL_DECODE_ONLY,prefix=off,async=off,max_num_seqs=32`。

### 固定并发与容量边界

输入按分词器 ID 构造，逐响应核对 prompt 与 completion 长度。默认输出 128，32k 必须给生成留足上下文。下面的点位仅为计划，先从小并发开始。服务的 max-num-seqs 和图形状会限制实际 decode 批次。客户端并发不能代替执行证据。

```bash
python3 "$perf/run_kv_eval.py" "${common[@]}" --tag B0 --policy native \
  --config "$CONFIG" --contexts 4096,8192,16384 --output-tokens 128 \
  --concurrency 1,4,8,16 --count 64 --warmup 4 --output "$out/B0-length.json"
```

- KV 采样峰值约 30%–50% 可作低压力参考，80%–95% 作临界参考。用 B0 实际水位、等待数和抢占确认。若顶档仍无压力，单独扩大到 c24/c32 或加长输入。出现超长拒绝或 OOM 时记录边界，先处理可用性。
- 保持同样的总显存上限。另做固定 KV 池字节对照时单列。记录最紧张卡的权重、GDN、图池、临时页、回退预留、可驻留 token 与真实页复用证据。`KVpeak` 是引擎逻辑水位，无法代替设备物理显存。
- 每点默认串行预热 1 条，不计时。预热和正式输入不同。首次编译和目标图形状另行预热。重复计时前清理前缀状态或重新启动服务，同一交叉块内用相同种子与等量预热。未指定共享前缀时也应排除跨轮遗留缓存。

### 固定到达流与突发流

先用 B0 固定并发的完成请求/s 估计起点，再用 `--rates` 逐级找到开始抢占的到达率 λ。围绕 0.8λ、λ、1.1λ、1.2λ 复测。若先受 TPOT 限制，记录这一事实，不人为认定已达到显存瓶颈。下例数字仅演示语法。

```bash
arm=B0
policy=native
python3 "$perf/run_kv_eval.py" "${common[@]}" --tag "$arm" --policy "$policy" \
  --config "$CONFIG" --contexts 8192 --output-tokens 256 --concurrency 32 \
  --count 128 --rates 0.8,1,1.1,1.2 --burst 4 --output "$out/$arm-burst.json"
```

`--burst 1` 均匀到达，4 表示每 4 个请求同时到达，平均速率不变。另加 `--prefix 4096` 可单测 4096 token 公共前缀，单独命名、全组重跑。合成共享前缀不能代替多轮会话。线程池积压会增加 dispatch95，过高时扩大客户端线程数并对所有组重跑。

## 如何比较

```bash
# 同一套点位、相同顺序。B0 永远放第一列，按需追加已完成的组。
python3 "$perf/compare_kv.py" engine "$out/B0-burst.json" "$out/B3-burst.json" \
  --target 90 --output "$out/B3-vs-B0"
# 接受 #50 local24_serial 合集、单次 results JSON、离线报告或 JiuwenSwarm tasks.jsonl
python3 "$perf/compare_kv.py" tasks "$out/B0-tasks.json" "$out/B4-tasks.json" \
  --output "$out/agent-vs-B0"
```

输入按顺序排列，第一份为分母，结果打印 Markdown 并输出同名 .md 与 .json。各输入使用不同文件名和运行标签。引擎拒绝跨模型、快照、TP、硬件预算、SLO、请求指纹或不同扫描计划比较。允许有意变更构建和开关，比较前核对两端元数据。启动失败单独记录。正式请求有失败时返回非零、保留报告，未完成的扫描不计算速度比。

| 指标 | 口径 |
| --- | --- |
| tok/s、speed× | 完整成功输出 token 合计除以整点墙钟时间，包含排队与排空。任一端有失败时隐藏该点 speed× |
| TTFT95、TPOT95、E2E95 | 单位秒。对完整请求取 P95。定时到达时 TTFT 和 E2E 从计划到达起算，TPOT 为首末 token 间隔除以输出数减一 |
| SLO%、good/s | 同时满足 TTFT ≤ 2 s、平均 TPOT ≤ 100 ms 的完整请求数，分别除以全部到达数和墙钟秒数。失败、超时、截断均不达标。阈值可配，默认参照 [Downshift](https://arxiv.org/html/2612.18060v2#S4.SS1) |
| 最高实测达标到达率 | 每个上下文和客户端并发下，联合达标率 ≥90% 的最高已测输入速率。全不达标留空。最高档仍达标时继续探测。正式容量需长时间复验，确认等待队列不持续增长 |
| KVpeak、wait_peak、preempt、prefix_hit | 每 0.5 s 采样 /metrics。前两项取引擎峰值，后两项是抢占计数增量和命中 token 增量/查询 token 增量。缺指标或检测到计数器重置时相应值留空。短峰可能漏采，计数器需独占服务 |
| Agent | 按任务 ID 和 repeat 严格配对，分难度报告完成、成功、双向翻转、全体均值、P95 和共同成功耗时比。saved% 为 1−候选均值/基线均值，包含失败、工具和重试。耗时范围以 runner 的原始逐题计时为准 |

任务文件必须来自同模型、卡组、数据、到达流、评分和重试规则。旧报告缺少的元数据需人工核对。离线/Pi 子集只作回归。真实 Agent 还需记录任务到达、服务排队、模型、工具、重试、超时和结束时间，按难度与风险分层。#50 串行任务不与 c4/c8 探针合并。比较动态策略时另将质量达标的最佳固定精度作为分母。

## 晋级条件

1. **正确性优先。** 独立确认低精度物理写入、scale 版本、实际图命中、跨页、混批、回退和多卡一致性。8B 按运行时层数和本地 KV 头数校验。只发出请求参数不能证明精度生效。
2. **同并发速度。** 相同图模式下先筛选。冻结入围提交，至少 6 个独立交叉块交替 ABBA/BAAB，按块计算吞吐几何均值之比的单侧 95% 下界。≥0.95 记追平，>1 才主张稳定领先。TTFT、TPOT P95 退化均 ≤5%。单轮工具表只作描述统计。
3. **容量收益另验。** 同总显存和延迟限制下，建议以可持续达标到达率提升 ≥20% 为阶段目标，同时报告抢占、排队、重算与前缀命中。确认真实归还、再分配和峰值，不能用 CPU 预算代替。固定并发未领先仍可独立验证容量路径。
4. **最终目标。** 在独立留出集上，相对最佳可部署全 BF16，全部任务平均端到端耗时下降 ≥10%，成功率差单侧 95% 下界 ≥−2 个百分点。工具的 lower95pp 使用配对退化概率的 Clopper–Pearson 单侧上界取负，忽略改善项，因此保守。只适用于独立任务。重复 ID 留空。同一轨迹的关联任务需另按会话分组推断。24/28 题不能验收。证据不足保留 BF16。
