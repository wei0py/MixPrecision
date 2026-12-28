#!/usr/bin/env python3
"""Generate MixKV engine-performance datasets (deterministic, seed 910)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED_NOTE = 910
PAD = " The maintenance log for device {:05d} remains within the approved threshold."
QUESTION = (
    "Summarize whether any device in the log is outside the approved threshold. "
    "Reply with one word: ok."
)
THREE_WAY = ("bf16", "int8", "int4")


def pad_prompt(target_chars: int) -> str:
    parts = [QUESTION]
    index = 0
    while sum(len(part) for part in parts) < target_chars:
        parts.append(PAD.format(index))
        index += 1
    return "".join(parts)


def custom_row(prefix: str, index: int, target_chars: int, output_tokens: int) -> dict:
    return {
        "id": f"{prefix}-{index:03d}",
        "prompt": pad_prompt(target_chars),
        "output_tokens": output_tokens,
    }


def mixed_row(prefix: str, index: int, target_chars: int, output_tokens: int, precision: str) -> dict:
    row = custom_row(prefix, index, target_chars, output_tokens)
    row["kv_cache_precision"] = precision
    return row


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def spread_low_precision(index: int, count: int, low_count: int) -> bool:
    """Return True when this index should take the low-precision slot.

    Bresenham spacing keeps the requested ratio while interleaving bf16 and
    quantized requests, so a concurrent client actually mixes formats in one
    decode batch.
    """
    if count <= 0:
        return False
    return ((index + 1) * low_count) // count > (index * low_count) // count


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    lengths = (
        ("custom-256.jsonl", 256, 64, 32, 64),
        ("custom-1024.jsonl", 1024, 64, 64, 128),
        ("custom-2048.jsonl", 2048, 32, 128, 128),
    )
    manifest = {"seed": SEED_NOTE, "files": []}

    for name, chars, count, _, output_tokens in lengths:
        rows = [custom_row(Path(name).stem, index, chars, output_tokens) for index in range(count)]
        write_jsonl(output_dir / name, rows)
        manifest["files"].append({"name": name, "count": count, "target_chars": chars, "output_tokens": output_tokens})

    sharegpt = []
    for index in range(48):
        chars = (512, 1024, 2048)[index % 3]
        sharegpt.append({
            "id": f"sg-{index:03d}",
            "conversations": [
                {"from": "human", "value": pad_prompt(chars)},
                {"from": "gpt", "value": "ok"},
            ],
        })
    (output_dir / "sharegpt-like.json").write_text(json.dumps(sharegpt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["files"].append({"name": "sharegpt-like.json", "count": len(sharegpt), "format": "sharegpt"})

    mixed_specs = (("mixed-25.jsonl", 0.25), ("mixed-50.jsonl", 0.50), ("mixed-75.jsonl", 0.75))
    for name, int8_ratio in mixed_specs:
        rows = []
        int8_count = round(64 * int8_ratio)
        for index in range(64):
            precision = "int8" if spread_low_precision(index, 64, int8_count) else "bf16"
            rows.append(mixed_row(Path(name).stem, index, 1024, 128, precision))
        write_jsonl(output_dir / name, rows)
        manifest["files"].append({
            "name": name,
            "count": 64,
            "int8_ratio": int8_ratio,
            "interleaved": True,
            "target_chars": 1024,
        })

    three_way_rows = []
    for index in range(63):
        three_way_rows.append(mixed_row("mixed-3way", index, 1024, 128, THREE_WAY[index % 3]))
    write_jsonl(output_dir / "mixed-3way.jsonl", three_way_rows)
    manifest["files"].append({
        "name": "mixed-3way.jsonl",
        "count": len(three_way_rows),
        "precisions": list(THREE_WAY),
        "interleaved": True,
        "target_chars": 1024,
    })

    prefix = pad_prompt(2048)
    prefix_rows = []
    for index in range(32):
        precision = THREE_WAY[index % 3]
        unique = f" Session {index:03d} asks for the latest ticket id only."
        prefix_rows.append({
            "id": f"prefix-{index:03d}",
            "prompt": prefix + unique,
            "shared_prefix": prefix,
            "output_tokens": 64,
            "kv_cache_precision": precision,
        })
    write_jsonl(output_dir / "prefix-share.jsonl", prefix_rows)
    manifest["files"].append({"name": "prefix-share.jsonl", "count": 32, "shared_prefix_chars": len(prefix)})

    burst_rows = []
    arrival = 0
    for index in range(64):
        precision = "int8" if index % 2 else "bf16"
        burst_rows.append({
            "id": f"burst-{index:03d}",
            "prompt": pad_prompt(512),
            "output_tokens": 64,
            "arrival_ms": arrival,
            "kv_cache_precision": precision,
        })
        arrival += 40 if index % 8 else 4
    write_jsonl(output_dir / "burst-schedule.jsonl", burst_rows)
    manifest["files"].append({
        "name": "burst-schedule.jsonl",
        "count": 64,
        "span_ms": burst_rows[-1]["arrival_ms"],
        "precisions": ["bf16", "int8"],
    })

    burst_3way = []
    arrival = 0
    for index in range(63):
        burst_3way.append({
            "id": f"burst-3way-{index:03d}",
            "prompt": pad_prompt(512),
            "output_tokens": 64,
            "arrival_ms": arrival,
            "kv_cache_precision": THREE_WAY[index % 3],
        })
        arrival += 40 if index % 8 else 4
    write_jsonl(output_dir / "burst-schedule-3way.jsonl", burst_3way)
    manifest["files"].append({
        "name": "burst-schedule-3way.jsonl",
        "count": len(burst_3way),
        "span_ms": burst_3way[-1]["arrival_ms"],
        "precisions": list(THREE_WAY),
    })

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    generate(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
