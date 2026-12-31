"""Generate the independent synthetic Agent holdout set.

Frozen split: seed 20261231, 14 variants per difficulty/task type, 168 tasks.
It is disjoint from dataset/agent-baseline.jsonl (seed 910) and the offline
28-task regression suites. Task IDs, difficulty, tool dependency and scoring
use the same matcher as the local baseline runner; context prompts explicitly
ask for the ticket id expected by the frozen scorer.
"""

import hashlib
import json
import random
from pathlib import Path

SEED = 20261231
VARIANTS = 14


def generate():
    rng = random.Random(SEED)
    output = "只输出答案，不要加解释或格式。"
    alerts = (
        ("备份任务完成，校验值一致。", "磁盘写入失败，数据需要回滚。"),
        ("重试后链路恢复，最终状态为 OK。", "主链路恢复，但备用链路仍然中断。"),
        ("监控曾短暂超阈值，复测已恢复且无数据损坏。", "探针显示恢复，但复查确认仍有未修复的数据损坏。"),
        ("发布检查全部通过，服务已经就绪。", "服务启动失败并持续报错。"),
        ("巡检发现告警，重新执行后全部通过。", "重试仍未通过，任务保持失败。"),
    )
    for level, difficulty in enumerate(("easy", "medium", "hard")):
        for variant in range(VARIANTS):
            suffix = f"{difficulty}-{variant + 1:02d}"
            alert_index = (variant * 2 + level) % len(alerts)
            expected_alert = "告警" if alert_index % 2 else "正常"
            yield {
                "id": f"holdout-classify-{suffix}",
                "task": "classify",
                "difficulty": difficulty,
                "risk": "low",
                "prompt": (
                    "按最终状态判断运维事件。当前仍有故障或数据损坏时输出告警，"
                    f"其余输出正常。{output}\n事件记录 R{level + 1}{variant + 1:02d}："
                    f"{alerts[alert_index][alert_index % 2]}"
                ),
                "expected": expected_alert,
            }

            count = (20, 80, 224)[level]
            ids = rng.sample(range(1000, 9999), count)
            codes = rng.sample(range(100000, 999999), count)
            target = (variant * 7 + 3) % count
            records = "\n".join(f"节点 N{node}，工单 T{code}" for node, code in zip(ids, codes))
            yield {
                "id": f"holdout-context-{suffix}",
                "task": "context_lookup",
                "difficulty": difficulty,
                "risk": "low",
                "prompt": (
                    f"查询节点 N{ids[target]} 的工单号。只输出 T 开头的工单号，不要加解释或格式。"
                    f"\n\n{records}"
                ),
                "expected": f"T{codes[target]}",
            }

            early = rng.randint(31, 79)
            later = rng.randint(17, 43)
            reject = rng.randint(4, 19)
            transfer = rng.randint(3, 14)
            question = f"早班验收 {early} 件，晚班验收 {later} 件。"
            total = early + later
            if level >= 1:
                question += f"其中复查退回 {reject} 件。"
                total -= reject
            if level >= 2:
                question += f"又有 {transfer} 件从其他班组转入并验收。"
                total += transfer
            yield {
                "id": f"holdout-reason-{suffix}",
                "task": "reasoning",
                "difficulty": difficulty,
                "risk": "low",
                "prompt": f"{question}最终验收件数是多少？{output}",
                "expected": str(total),
            }

            count = (6, 16, 40)[level]
            codes = rng.sample(range(100000, 999999), count)
            target = (variant * 5 + 1) % count
            base_index = (level * VARIANTS + variant) * 100
            entries = [
                f"设备 D{base_index + index:04d}\t校验码 C{code}"
                for index, code in enumerate(codes)
            ]
            rng.shuffle(entries)
            yield {
                "id": f"holdout-file-{suffix}",
                "task": "file_lookup",
                "difficulty": difficulty,
                "risk": "low",
                "prompt": (
                    f"请使用 read_file 读取当前工作目录的 records.txt，"
                    f"查找设备 D{base_index + target:04d} 的校验码。{output}"
                ),
                "fixture": "\n".join(entries) + "\n",
                "required_tool": "read_file",
                "expected": f"C{codes[target]}",
            }


def main():
    rows = list(generate())
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)) == 3 * VARIANTS * 4
    destination = Path(__file__).with_name("agent-holdout.jsonl")
    text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows)
    destination.write_text(text, encoding="utf-8")
    print(json.dumps({
        "seed": SEED,
        "variants": VARIANTS,
        "count": len(rows),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
