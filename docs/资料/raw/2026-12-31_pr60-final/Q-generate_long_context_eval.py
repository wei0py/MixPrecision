"""Generate frozen 16K-token multi-target retrieval and tool-refill samples.

Two disjoint splits (dev/holdout), each with 24 tasks:
- 12 retrieval tasks (2 targets at beginning/middle/end zones, 4 variants/zone)
- 12 tool-refill tasks (read_file returns a ~16K-token fixture, 2 targets)
Answers are located at the beginning, middle, and end of the records.
"""

import hashlib
import json
import random
from pathlib import Path

RECORDS = 920
DEVICES = 880
VARIANTS = 4


def build_split(seed: int, split: str):
    rng = random.Random(seed)
    output = "只输出答案，不要加解释或格式。"
    zones = ("begin", "middle", "end")
    for kind in ("retrieval_16k", "tool_refill_16k"):
        for zone in zones:
            for variant in range(1, VARIANTS + 1):
                n = RECORDS if kind == "retrieval_16k" else DEVICES
                ids = rng.sample(range(1000, 9999), n)
                codes = rng.sample(range(100000, 999999), n)
                if zone == "begin":
                    pos = (10 + variant, 70 + variant)
                elif zone == "middle":
                    pos = (n // 2 - 20 + variant, n // 2 + 25 + variant)
                else:
                    pos = (n - 80 - variant, n - 12 - variant)
                target_nodes = [ids[p] for p in pos]
                expected_codes = [f"T{codes[p]}" for p in pos]
                if kind == "retrieval_16k":
                    records = "\n".join(
                        f"节点 N{node}，工单 T{code}"
                        for node, code in zip(ids, codes)
                    )
                    yield {
                        "id": f"lc16k-{kind}-dev-{zone}-{variant:02d}"
                        if split == "dev"
                        else f"lc16k-{kind}-holdout-{zone}-{variant:02d}",
                        "task": kind,
                        "difficulty": "hard",
                        "risk": "low",
                        "answer_position": zone,
                        "prompt": (
                            f"依次查询节点 N{target_nodes[0]} 和节点 N{target_nodes[1]} 的工单号。"
                            "只输出两个 T 开头的工单号，用英文逗号分隔，不要空格或解释。"
                            f"\n\n{records}"
                        ),
                        "expected": ",".join(expected_codes),
                    }
                else:
                    target_pos = pos[0]
                    target_device = f"D{target_pos:04d}"
                    expected_code = f"C{codes[target_pos]}"
                    entries = [
                        f"设备 D{p:04d}\t校验码 C{code}"
                        for p, code in enumerate(codes)
                    ]
                    rng.shuffle(entries)
                    yield {
                        "id": f"lc16k-{kind}-dev-{zone}-{variant:02d}"
                        if split == "dev"
                        else f"lc16k-{kind}-holdout-{zone}-{variant:02d}",
                        "task": kind,
                        "difficulty": "hard",
                        "risk": "low",
                        "answer_position": zone,
                        "prompt": (
                            f"请使用 read_file 读取当前工作目录的 records.txt，"
                            f"查找设备 {target_device} 的校验码。"
                            "只输出一个 C 开头的校验码，不要加解释或格式。"
                        ),
                        "fixture": "\n".join(entries) + "\n",
                        "required_tool": "read_file",
                        "expected": expected_code,
                    }


def write_split(seed: int, split: str):
    rows = list(build_split(seed, split))
    path = Path(__file__).with_name(f"long-context-16k-{split}.jsonl")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return {"path": path.name, "seed": seed, "count": len(rows),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


if __name__ == "__main__":
    manifest = {
        "dev": write_split(2026123101, "dev"),
        "holdout": write_split(2026123102, "holdout"),
    }
    Path(__file__).with_name("long-context-16k-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
