"""Summarize paired checks without exporting prompt text, task IDs or responses."""

import argparse
import json
from pathlib import Path


def summarize(record):
    rows = record["tasks"]
    batch = record.get("batch", 8)
    if batch not in (8, 16, 24, 32) or record["kind"] not in ("offline", "retrieval"):
        raise ValueError("Unknown batch or task type")
    expected = 28 if record["kind"] == "offline" else max(24, batch)
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError("Missing or duplicate task")
    for i, r in enumerate(rows):
        if r["precision"] != ("bf16" if i % batch < batch // 4 else "int8"):
            raise ValueError("Unexpected KV assignment")
        if any(type(r[k]) is not bool for k in ("bf16", "fused", "exact")):
            raise ValueError("Incomplete scoring")
        if r["exact"] and r["bf16"] != r["fused"]:
            raise ValueError("Conflicting scores for identical responses")
    summary = {}
    for name in sorted({r["benchmark"] for r in rows}):
        group = [r for r in rows if r["benchmark"] == name]
        summary[name] = {
            "completed": len(group),
            "int8": sum(r["precision"] == "int8" for r in group),
            **{k: sum(r[k] for r in group) for k in ("bf16", "fused", "exact")},
            "lost": sum(r["bf16"] and not r["fused"] for r in group),
            "gained": sum(r["fused"] and not r["bf16"] for r in group),
        }
    return {
        "length": record["length"],
        "batch": batch,
        "kind": record["kind"],
        "resident": record.get("resident", 12),
        "min_steps": record.get("min_steps", 1),
        "nd_tile": record.get("nd_tile"),
        "balance_order": record.get("balance_order", False),
        "state_ids": record.get("state_ids", False),
        "weight_nz": record.get("weight_nz", False),
        "capture_map": record.get("capture_map", False),
        "direct_fia": record.get("direct_fia", False),
        "async_nd": record.get("async_nd", False),
        "unpad_gdn": record.get("unpad_gdn", False),
        "compact_static_nd": record.get("compact_static_nd", False),
        "reserve_generation": record.get("reserve_generation", False),
        "replay": record["replay"],
        "count": len(rows),
        "summary": summary,
    }


def check(path):
    results = [
        summarize(json.loads(line[8:]))
        for line in path.read_text().splitlines()
        if line.startswith("QUALITY ")
    ]
    if [r["kind"] for r in results] != ["offline", "retrieval"] or any(
        results[0][k] != results[1][k]
        for k in (
            "length",
            "batch",
            "resident",
            "reserve_generation",
            "min_steps",
            "nd_tile",
            "balance_order",
            "state_ids",
            "weight_nz",
            "capture_map",
            "direct_fia",
            "async_nd",
            "unpad_gdn",
            "compact_static_nd",
        )
    ):
        raise ValueError("Expected matching offline and retrieval suites")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", type=Path)
    for log in p.parse_args().logs:
        for result in check(log):
            print(json.dumps(result))
