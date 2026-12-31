"""Generate the independent PR #62 M4 paired task set (dev 40 + holdout 160).

Task families: long_retrieval, tool_refill, complex_reasoning, failure_retry.
The split is disjoint from dataset/long-context-16k-{dev,holdout}.jsonl and
dataset/agent-{baseline,holdout}.jsonl. Routing labels are based only on
pre-request metadata (difficulty, risk, tool dependency, context class), never
on expected answers or test results.
"""

import hashlib
import json
import random
from pathlib import Path

OUTPUT = "只输出答案，不要加解释或格式。"


def build_split(seed, split, variants):
    rng = random.Random(seed)
    for family in ("long_retrieval", "tool_refill", "complex_reasoning", "failure_retry"):
        for variant in range(variants):
            suffix = f"{split}-{family}-{variant + 1:03d}"
            if family == "long_retrieval":
                n = 920
                ids = rng.sample(range(1000, 9999), n)
                codes = rng.sample(range(100000, 999999), n)
                zone = ("begin", "middle", "end")[variant % 3]
                pos = (12 + variant, n // 2 - 15 + variant, n - 20 - variant)[variant % 3]
                records = "\n".join(f"节点 N{node}，工单 T{code}" for node, code in zip(ids, codes))
                yield {
                    "id": f"pr62-{suffix}",
                    "task": "long_retrieval",
                    "difficulty": "hard",
                    "risk": "low",
                    "tool_dependencies": [],
                    "context_class": "long_16k",
                    "answer_position": zone,
                    "prompt": (
                        f"查询节点 N{ids[pos]} 的工单号。只输出 T 开头的工单号，不要加解释或格式。"
                        f"\n\n{records}"
                    ),
                    "expected": f"T{codes[pos]}",
                }
            elif family == "tool_refill":
                n = 880
                codes = rng.sample(range(100000, 999999), n)
                target = rng.randrange(n)
                base = variant * 1000
                entries = [
                    f"设备 D{base + p:05d}\t校验码 C{code}" for p, code in enumerate(codes)
                ]
                rng.shuffle(entries)
                yield {
                    "id": f"pr62-{suffix}",
                    "task": "tool_refill",
                    "difficulty": "hard",
                    "risk": "low",
                    "tool_dependencies": ["read_file"],
                    "context_class": "long_16k",
                    "prompt": (
                        "请使用 read_file 读取当前工作目录的 records.txt，"
                        f"查找设备 D{base + target:05d} 的校验码。"
                        "只输出一个 C 开头的校验码，不要加解释或格式。"
                    ),
                    "fixture": "\n".join(entries) + "\n",
                    "required_tool": "read_file",
                    "expected": f"C{codes[target]}",
                }
            elif family == "complex_reasoning":
                # Deterministic multi-step arithmetic with easy/medium/hard depth.
                bucket = variant % 10
                difficulty = "easy" if bucket < 5 else ("medium" if bucket < 8 else "hard")
                a, b = rng.randint(20, 80), rng.randint(10, 60)
                c, d = rng.randint(5, 30), rng.randint(2, 9)
                if difficulty == "easy":
                    total = a + b - c
                    prompt = f"计算 {a} + {b} - {c} 的结果。{OUTPUT}"
                elif difficulty == "medium":
                    total = (a + b - c) * d
                    prompt = f"计算 ({a} + {b} - {c}) × {d} 的结果。{OUTPUT}"
                else:
                    total = (a + b - c) * d + a - b
                    prompt = f"计算 ({a} + {b} - {c}) × {d} + {a} - {b} 的结果。{OUTPUT}"
                yield {
                    "id": f"pr62-{suffix}",
                    "task": "complex_reasoning",
                    "difficulty": difficulty,
                    "risk": "low",
                    "tool_dependencies": [],
                    "context_class": "short",
                    "prompt": prompt,
                    "expected": str(total),
                }
            else:
                bucket = variant % 10
                difficulty = "easy" if bucket < 5 else ("medium" if bucket < 8 else "hard")
                if difficulty == "easy":
                    attempts, ok = rng.randint(1, 3), True
                    expected = "成功" if ok else "失败"
                    prompt = (
                        f"任务首次执行失败，随后连续重试 {attempts} 次均成功。"
                        f"最终状态是什么？{OUTPUT}只能输出“成功”或“失败”。"
                    )
                elif difficulty == "medium":
                    attempts, fails = rng.randint(3, 6), rng.randint(1, 2)
                    remaining = attempts - fails
                    expected = "成功" if remaining >= 2 else "失败"
                    prompt = (
                        f"任务共重试 {attempts} 次，其中前 {fails} 次失败，其余全部成功。"
                        f"若成功重试不少于 2 次则输出“成功”，否则输出“失败”。{OUTPUT}"
                    )
                else:
                    attempts, fails = rng.randint(4, 8), rng.randint(2, 3)
                    remaining = attempts - fails
                    expected = str(remaining)
                    prompt = (
                        f"任务最多重试 {attempts} 次，其中 {fails} 次失败，其余成功。"
                        f"成功重试多少次？{OUTPUT}"
                    )
                yield {
                    "id": f"pr62-{suffix}",
                    "task": "failure_retry",
                    "difficulty": difficulty,
                    "risk": "low",
                    "tool_dependencies": [],
                    "context_class": "short",
                    "prompt": prompt,
                    "expected": expected,
                }


def main():
    manifest = {}
    for split, seed, variants in (("dev", 2026123121, 10), ("holdout", 2026123122, 40)):
        rows = list(build_split(seed, split, variants))
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)) == variants * 4
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path = Path(__file__).with_name(f"pr62-routing-{split}.jsonl")
        path.write_text(text, encoding="utf-8")
        manifest[split] = {
            "path": path.name,
            "seed": seed,
            "count": len(rows),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    Path(__file__).with_name("pr62-routing-dataset-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
