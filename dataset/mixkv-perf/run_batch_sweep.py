#!/usr/bin/env python3
"""Sweep client concurrency (batch size) for MixKV vs single-precision loads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_mixed_bench import run  # noqa: E402


def parse_ints(value: str) -> list[int]:
    items = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not items or any(item < 1 for item in items):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return items


def parse_modes(value: str) -> list[str]:
    items = [part.strip() for part in value.split(",") if part.strip()]
    allowed = {"bf16", "int8", "int4", "mixed", "auto"}
    if not items or any(item not in allowed for item in items):
        raise argparse.ArgumentTypeError(f"modes must be in {sorted(allowed)}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,24,32")
    parser.add_argument("--modes", default="bf16,int8,int4,mixed")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--send-precision", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    batch_sizes = parse_ints(args.batch_sizes)
    modes = parse_modes(args.modes)

    if args.dry_run:
        print(json.dumps({
            "dataset": str(args.dataset),
            "batch_sizes": batch_sizes,
            "modes": modes,
            "send_precision": args.send_precision,
        }, indent=2))
        return

    rows = []
    for mode in modes:
        override = None if mode == "mixed" else mode
        send_precision = True
        for batch in batch_sizes:
            ns = SimpleNamespace(
                dataset=args.dataset,
                base_url=args.base_url,
                model=args.model,
                concurrency=batch,
                timeout=args.timeout,
                limit=args.limit,
                send_precision=send_precision,
                precision_override=override,
                schedule=False,
            )
            report = run(ns)
            summary = dict(report["summary"])
            summary.update({"mode": mode, "batch_size": batch, "precision_override": override})
            rows.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)

    payload = {
        "dataset": str(args.dataset),
        "batch_sizes": batch_sizes,
        "modes": modes,
        "results": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if any(row.get("failed") for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
