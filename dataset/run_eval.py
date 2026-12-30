#!/usr/bin/env python3
"""Select the legacy MixKV engine suite or the new KV evaluation suite."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITES = {
    "legacy": ROOT / "mixkv-perf" / "run_mixed_bench.py",
    "legacy-sweep": ROOT / "mixkv-perf" / "run_batch_sweep.py",
    "kv-eval": ROOT / "mixkv-eval" / "run_kv_eval.py",
    "kv-compare": ROOT / "mixkv-eval" / "compare_kv.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Remaining arguments are forwarded to the selected suite.",
    )
    parser.add_argument(
        "--suite",
        choices=tuple(SUITES),
        help="legacy / legacy-sweep keep the original mixkv-perf tests; "
        "kv-eval / kv-compare run the new 8B evaluation package",
    )
    parser.add_argument("--list-suites", action="store_true", help="Print suite names and script paths")
    args, rest = parser.parse_known_args()
    if args.list_suites:
        for name, path in SUITES.items():
            print(f"{name}\t{path.relative_to(ROOT.parent)}")
        return 0
    if not args.suite:
        parser.error("choose --suite legacy, legacy-sweep, kv-eval or kv-compare")
    script = SUITES[args.suite]
    completed = subprocess.run([sys.executable, str(script), *rest])
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
