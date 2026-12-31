"""Freeze default-off M4 task-ID routing manifests from pre-request metadata only."""

import argparse
import hashlib
import json
from pathlib import Path

RULE = {
    "name": "pr62-m4-easy-lowrisk-short-no-tool",
    "condition": {
        "difficulty": "easy",
        "risk": "low",
        "tool_dependencies": "none",
        "context_class": "short",
    },
    "int8_precision": "int8",
    "default_precision": "bf16",
    "note": "Labels and expected answers are never read. Unknown/hard/high-risk/tool/long tasks stay BF16.",
    "verified_benefit_interval": {
        "backend": "goal/pr62-m2-batch-wait @ df2e83b + default-off wait switch",
        "scope": "short-context explicit INT8 (pure int8 graph replay 31/31 in M1 reuse; no quality regression in PR #61 dev)",
        "excluded": ["context_class=long_16k", "tool_dependencies non-empty", "difficulty!=easy", "risk!=low"],
    },
}


def decide(row):
    if (
        row.get("difficulty") == "easy"
        and row.get("risk") == "low"
        and not row.get("tool_dependencies")
        and row.get("context_class") == "short"
    ):
        return "int8", "easy_lowrisk_short_no_tool_verified_interval"
    reasons = []
    if row.get("difficulty") != "easy":
        reasons.append("difficulty")
    if row.get("risk") != "low":
        reasons.append("risk")
    if row.get("tool_dependencies"):
        reasons.append("tool_dependency")
    if row.get("context_class") != "short":
        reasons.append("context_class")
    return "bf16", "default_bf16:" + ",".join(reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    raw = args.dataset.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    tasks = {}
    for row in rows:
        precision, reason = decide(row)
        tasks[row["id"]] = {
            "precision": precision,
            "reason": reason,
            "difficulty": row.get("difficulty"),
            "risk": row.get("risk"),
            "tool_dependencies": row.get("tool_dependencies", []),
            "context_class": row.get("context_class"),
        }
    manifest = {
        "version": 1,
        "dataset": args.dataset.name,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "rule": RULE,
        "tasks": tasks,
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8")
    counts = {}
    for entry in tasks.values():
        counts[entry["precision"]] = counts.get(entry["precision"], 0) + 1
    print(json.dumps({
        "dataset": args.dataset.name,
        "dataset_sha256": manifest["dataset_sha256"],
        "manifest": args.output.name,
        "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "counts": counts,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
