# 910B任务 · 四卡 910B4 执行单 · 2027-01-01

**保留原生 BF16。** 固定页混批已能连续输出，短样仍慢于原生。先查 M5 页差，独立推进 M10 全 BF16 对照、M11 容量验证和 M12 影子选档。暂停现有固定页候选的完整 S3、扩图和 8B 长测。未取得 Agent 端到端收益。

[原任务 #69](https://github.com/wei0py/MixPrecision/pull/69) · [执行与验收协议 d1cc287](https://github.com/wei0py/MixPrecision/blob/d1cc287a19c203823cd3a89ba0089afecb8d0dfb/docs/资料/mixkv-910b4-iteration.md) · [上轮交接](https://github.com/wei0py/MixPrecision/pull/69#issuecomment-8250656393) · [进度](../进度.md) · [性能对照](../性能对照.md)

## 结果能支持哪些决策

| 回传 | 已核对 | 仍缺的证据与决策 |
| --- | --- | --- |
| [#72 M5](2026-12-31_mixkv-pr69-m5.md) · `e5966d2` | 4B TP1 四种形状各 8/8 输出匹配，抢占 36 次后 4/4 完成。关 trace 35.63 对 B0 46.36 tok/s | [逐页汇总](raw/2026-12-31_pr69-m5/m5_state_compare.json)中 INT8 i0 精确 16/16 行，i1 为 0/16。G0 待查，暂停该路径晋级 |
| [#73 M6](2026-12-31_mixkv-pr69-m6.md) · `423a501` | 4+4 合格 6/6 回放，占全部混合步 6/55，另 49 步按形状回退。开 trace 为 M5 的 0.964× | 仅有单次对照，缺回退耗时与重复轮。暂不增加图形状，不用 4+4 推断 2+6 |
| [#74 M11](../../dataset/mixkv-eval/run_kv_eval.py) · `c476039` | 客户端显式 `mixed75`、分配指纹、预览与[测试](../../tests/test_mixkv_eval.py)可用 | CPU 已验证请求分配。还需真实接收、逐层执行与取消复用证据 |
| [#75 M7](2026-12-31_mixkv-pr69-m7.md) · `a87d2ae` | TP2 默认预算 KV 10.42 GiB、侧车 5.21 GiB，每 rank 33 次混图回放。追加的 1.9 GB 限额与 rank1 缺图用例均有输出记录 | 缺图同退由报告记录。补逐 rank 日志与单侧通信超时、重建首批，勿把限额测试当作实际抢占计数 |
| [#76 M9](2026-12-31_mixkv-pr69-m9.md) · `5dbec15` | TP2 混批相对各自 B0，4B 0.687×、8B 0.743×。8B I2A 0.943×，预留后可启动，KV 峰值利用率 0.984 | 8B B0/B2A 用父版，保留旧 OOM。只作暂停扩测的依据，同一 SHA 的正式比较未做 |

复核范围为 32 份 JSON。按模型和 TP 配对，12 组 16384 入、64 出、并发 8、计时 8 条的输入指纹组内一致。每组均完成 8 条，**每组联合 SLO 达标 0/8**，包括 B0。先定位满足延迟目标的到达率区间，再计算容量比。上述短样没有覆盖正式 S3 的 1024 输出、32 条计时，更不能代表整题成功率。

## 认领顺序与交付

本轮以发布此执行单的 **910B任务 PR** 为认领和交接入口。#69 只用于查上轮记录与仍在执行的工作。先核实现场作业、占卡、旧分支、未提交修改和已完成数据，在本轮 PR 登记 `任务 / 卡位 / 起点 SHA / 已有结果 / 本轮唯一变量 / 预计交卡时间`。已有认领优先，卡号可按拓扑调整。无卡先推进 CPU 工作。

评测结果从含 `13545c7` 的最新 main 另开分支，结果 PR 链接本轮任务 PR。后端独立提交。仅在已有授权和配额内使用空闲设备，不改生产默认、不自行合并。每 4 轮或累计 8 卡时先到者做一次检查点。连续两轮无改善换瓶颈，三个假设均无新证据则暂停该方向。出现错页、错误输出、OOM 或通信异常时停受影响实验，保留现场并排查。

使用 vLLM `08bdd90`，各方向独立分支、默认关闭。每轮交父子 SHA、实际加载版本、完整命令、配置、输入与校准指纹、脱敏原始数据、失败与回滚、卡时和下一步。禁止覆盖上一轮产物。

1. **卡 0 · M5 逐页复核，优先阻塞项。** 从 [Ascend #15](https://github.com/wei0py/vllm-ascend/pull/15) `9a86ffe` 开始。锁定 i0、i1 的 prompt token、生成前缀和有效长度。先让同精度参考自比，再对照混批，按请求、层、逻辑 token 和 KV 头映射到实际 block、slot，排除填充与未写区。交首个差异处量化前 K/V、scale、INT8 码和回读值，交换行序及物理页后复验。若相同量化输入仍写错，先修复并加回归。若输入已分歧，追到最早算子并用同输入重放证明因果。无法解释时阻断依赖此布局的性能晋级。
2. **卡 1 · M10 全 BF16 对照。** 从 Ascend `df2e83b` 复用 [#71](2026-12-31_mixkv-transfer.md) 公共优化。按原生 B0、显式 B2A、优化全 BF16 O16 分组。先只改变分块预填充，再逐项检查图、调度和空间预留。用同卡同快照、同预算的 S1 正确性和 16K/64/c8 短样，父版和候选各至少两次交替。输出一致、无新增失败后交 O16 配置和波动范围，记录 TTFT、TPOT、驻留、排队、抢占。无改善保留较优全 BF16 对照。
3. **卡 2 · M11 请求与容量。** 先核对 M50、M75 计时请求与服务端逐 ID 对应，c8 首组目标 4+4、2+6，记录每步实际比例、页格式、回退、取消复用和尾批。另从联合版移植紧凑 ND，逐项试当前块 BF16、页表更新。固定页与压缩页分开验 G0。拿到 O16 后在同卡分时做 16K/c8、c24 的等预算与等活跃数对照，先 96 或 512 出，再决定是否跑 S4。交物理字节、驻留曲线、排队、重算、分精度 P95 和达标吞吐。等活跃优势消失时仅追容量。S5/S6 先核实原生窗口 34816/36864 与显存，不扩窗。
4. **CPU → 卡 3 · M12 真实工具与影子选档。** 按 [M8 回传 #70](https://github.com/wei0py/MixPrecision/pull/70) 停止扩大旧路由。先重建真实工具环境和全 BF16 整题计时，按基线耗时占比分解长检索、工具回填、短请求等待和重试。只用请求前可见信息记录拟选精度，保持实际 BF16。交逐题工具证据、候选覆盖的总耗时比例和可节省时间上限。上限不足 10% 即调整覆盖范围，不动独立验收集。
5. **卡 2+3 释放后 · M7 安全复验。** 从 [Ascend #17](https://github.com/wei0py/vllm-ascend/pull/17) `1ac89da` 起，在隔离服务验证单侧超时、两侧停止、重启首批及取消后复用。两 rank 提交同一请求顺序、描述符、页表签名、退出和恢复日志，输出对齐同精度参考。出现挂起、错页或分歧立即停该项。M6 只在分步耗时显示回退为主因后重开，M9 只在有入围新版本后补同 SHA 对照。

## 扩测条件

- G0 逐页、输出、实际精度、抢占恢复和适用拓扑安全通过后，短样有依据才扩 S3。G1 要求 S3 吞吐 ≥0.95× B0，TTFT、TPOT P95 各退化 ≤5%，无新增失败或饥饿。可单独研究容量。
- G2 速度按至少 6 个独立 ABBA/BAAB 块，吞吐比单侧 95% 下界 >1。容量按相同到达流、显存和稳定队列，TTFT ≤2 s 且 TPOT ≤100 ms 的到达请求占比 ≥90%，最高可持续达标到达率相对最佳全 BF16 提升 ≥20%，两次独立复验。无达标基线先降到达率探边界，仍无分母则记未验收。
- G0、G1 和至少一项 G2 通过后冻结同一候选。G3 建议预先锁定至少 240 道独立新题，含真实工具、等待、失败和重试。分别对 B0 与最佳可部署全 BF16 要求全题平均端到端耗时降低 ≥10%，成功率差单侧 95% 下界 ≥−2 个百分点。完成和成功分列。

## 客户端预览

[30 格清单](mixkv-910b4-matrix.csv)沿用 #69 六档负载和五组对照，`policy` 为当前 CLI 参数，`prerequisite` 为实测前置条件。下列命令在本任务分支的仓库根目录运行。测试使用本地模拟服务，预览不访问推理服务。

```sh
PYTHONPATH=algorithm python3 -m unittest discover -s tests -p 'test_mixkv_eval.py'
python3 - <<'PY'
import csv, json, subprocess, sys
from pathlib import Path
with Path("docs/资料/mixkv-910b4-matrix.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
arms = {"B0":"native", "O16":"bf16", "I":"int8", "M50":"mixed", "M75":"mixed75"}
assert len(rows) == 30
assert {(r["point"], r["arm"]) for r in rows} == {
    (f"S{i}", a) for i in range(1, 7) for a in arms}
plans = {}
for r in rows:
    n, out, c, w, count = (int(r[k]) for k in
        ("input_tokens","output_tokens","concurrency","min_window","count"))
    assert n + out == w and count == max(32, 2*c)
    arm, policy, point = r["arm"], r["policy"], r["point"]
    assert policy == arms[arm]
    tag = point + "-" + arm
    cmd = [sys.executable, "dataset/run_eval.py", "--suite","kv-eval",
           "--model","Qwen3.5-4B", "--snapshot","preview","--hardware","910B4",
           "--tp","1","--build","preview","--config","preview","--tag",tag,
           "--policy",policy,"--contexts",str(n),"--output-tokens",str(out),
           "--concurrency",str(c),"--count",str(count),"--max-model-len",str(w),
           "--seed","910","--warmup","1","--output",tag+".json","--dry-run"]
    data = json.loads(subprocess.check_output(cmd))
    case, = data["cases"]
    assert [case[k] for k in ("input","output","concurrency","count")] == [n,out,c,count]
    assert data["meta"]["policy"] == policy and case == plans.setdefault(point, case)
    counts = data["precision_preview"][0]["precision_counts"]
    assert sum(counts.values()) == count
    assert counts.get("int8", 0)*100 == count*int(r["int8_pct"])
    if arm == "M75":
        assert counts == {"bf16": count//4, "int8": 3*count//4}
print(len(rows), "dry-run OK")
PY
```
