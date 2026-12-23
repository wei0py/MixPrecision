"""Generate the synthetic, deterministic JiuwenSwarm precision baseline."""

import json
import random
from pathlib import Path


def generate():
    rng = random.Random(910)
    output = "只输出答案，不要加解释或格式。"
    alerts = (
        ("备份完成，校验匹配。", "磁盘写入失败。"),
        ("第一次重试成功，最终状态为 OK。", "主链路恢复，备用链路仍中断。"),
        ("早先监控超阈值，复测恢复且无其他故障。", "探针显示服务恢复，但复查确认有未修复的数据损坏。"),
    )
    for level, difficulty in enumerate(("easy", "medium", "hard")):
        for variant in range(2):
            suffix = f"{difficulty}-{variant + 1}"
            yield {
                "id": f"classify-{suffix}", "task": "classify", "difficulty": difficulty,
                "risk": "low",
                "prompt": (
                    "按最终状态判断运维事件。当前仍有故障或数据损坏时输出告警，"
                    f"其余输出正常。{output}\n事件：{alerts[level][variant]}"
                ),
                "expected": ("正常", "告警")[variant],
            }

            count = (16, 64, 192)[level]
            ids = rng.sample(range(1000, 9999), count)
            codes = rng.sample(range(100000, 999999), count)
            target = (count // 4, 3 * count // 4)[variant]
            records = "\n".join(f"节点 N{node}，工单 T{code}" for node, code in zip(ids, codes))
            yield {
                "id": f"context-{suffix}", "task": "context_lookup", "difficulty": difficulty,
                "risk": "low",
                "prompt": f"查询节点 N{ids[target]} 的工单。{output}\n\n{records}",
                "expected": f"T{codes[target]}",
            }

            early, later, reject, transfer = [
                rng.randint(low, high) for low, high in ((35, 65), (20, 35), (3, 15), (2, 10))
            ]
            question = f"早班验收 {early} 件，晚班验收 {later} 件。"
            total = early + later
            if level >= 1:
                question += f"其中复查退回 {reject} 件。"
                total -= reject
            if level >= 2:
                question += f"又有 {transfer} 件从其他班组转入并验收。"
                total += transfer
            yield {
                "id": f"reason-{suffix}", "task": "reasoning", "difficulty": difficulty,
                "risk": "low",
                "prompt": f"{question}最终验收件数是多少？只输出一个十进制整数。",
                "expected": str(total),
            }

            count = (4, 12, 32)[level]
            codes = rng.sample(range(100000, 999999), count)
            target = (count // 4, 3 * count // 4)[variant]
            entries = [f"设备 D{index:03d}\t校验码 C{code}" for index, code in enumerate(codes)]
            rng.shuffle(entries)
            yield {
                "id": f"file-{suffix}", "task": "file_lookup", "difficulty": difficulty,
                "risk": "low",
                "prompt": (
                    f"请使用 read_file 读取当前工作目录的 records.txt，"
                    f"查找设备 D{target:03d} 的校验码。{output}"
                ),
                "fixture": "\n".join(entries) + "\n",
                "required_tool": "read_file",
                "expected": f"C{codes[target]}",
            }


if __name__ == "__main__":
    destination = Path(__file__).with_name("agent-baseline.jsonl")
    with destination.open("w", encoding="utf-8") as stream:
        for item in generate():
            print(json.dumps(item, ensure_ascii=False), file=stream)
