"""Summarize paired checks without exporting prompt text, task IDs or responses."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(record, *, steady=False):
    rows = record["tasks"]
    if record.get("calibration_peak") not in (None, 96, 110, 120):
        raise ValueError("Unexpected calibration peak")
    if (
        record.get("long_quality")
        and (not steady or "prompt_range" in record)
        and record.get("prompt_range") != [record["length"]] * 2
    ):
        raise ValueError("Expected exact-length quality prompts")
    if record.get("protect_order") and not (
        record.get("protect_tools")
        and (record.get("quality_holdout") or record.get("transfer_suite"))
    ):
        raise ValueError("Invalid event-order policy")
    transfer = record.get("transfer_suite", False)
    single = record.get("single_gate", False)
    short = record.get("short_events", False)
    if type(single) is not bool or (single and not short):
        raise ValueError("Invalid single gate task")
    if type(short) is not bool or (short and not transfer):
        raise ValueError("Invalid short-event suite")
    readonly = record.get("allow_readonly_int8", False)
    if (
        type(transfer) is not bool
        or type(readonly) is not bool
        or (readonly and not transfer)
    ):
        raise ValueError("Unexpected read-only policy")
    if transfer and (
        not steady
        or not record.get("protect_tools")
        or not record.get("long_quality")
        or record.get("quality_holdout")
        or record.get("prompt_range") != [record["length"]] * 2
    ):
        raise ValueError("Invalid transfer suite")
    batch = record.get("batch", 8)
    if batch not in (8, 16, 24, 32) or record["kind"] not in ("offline", "retrieval"):
        raise ValueError("Unknown batch or task type")
    shift = record.get("prompt_shift", 0)
    if not 0 <= shift < batch or (shift and record.get("protect_tools")):
        raise ValueError("Invalid quality prompt shift")
    count = record.get("bf16_requests")
    if count is not None and (
        type(count) is not int
        or not 0 < count < batch
        or record.get("protect_tools")
        or record.get("balance_order")
        or not record.get("compact_static_nd")
    ):
        raise ValueError("Invalid BF16 group")
    expected = 28 if record["kind"] == "offline" else max(24, batch)
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError("Missing or duplicate task")
    for i, r in enumerate(rows):
        high = (i - shift) % batch < (batch // 4 if count is None else count)
        if record.get("protect_tools") and record["kind"] == "offline":
            high = r["benchmark"] in (
                "bfcl-offline",
                "tau2-retail-offline",
                "room",
                "parcel",
            )
            if transfer:
                high = r["benchmark"] == "curation" or (
                    r["benchmark"] == "catalog" and not readonly
                )
            if record.get("protect_order") and r["benchmark"] in ("latest", "gates"):
                high = True
        if r["precision"] != ("bf16" if high else "int8"):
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
    composition = {k: v["completed"] for k, v in summary.items()}
    if (
        record.get("quality_holdout")
        and record["kind"] == "offline"
        and (
            not record.get("long_quality")
            or composition != {"seal": 6, "latest": 6, "room": 8, "parcel": 8}
        )
    ):
        raise ValueError("Unexpected holdout composition")
    if transfer and composition != {"curation": 7, "catalog": 9, "join": 6, "gates": 6}:
        raise ValueError("Unexpected transfer suite composition")
    return {
        "transfer_suite": transfer,
        "short_events": short,
        "single_gate": single,
        "allow_readonly_int8": readonly,
        "length": record["length"],
        "calibration_peak": record.get("calibration_peak"),
        "quality_holdout": record.get("quality_holdout", False),
        "protect_order": record.get("protect_order", False),
        "holdout_seed": record.get(
            "holdout_seed", 245 if record.get("quality_holdout") else None
        ),
        "protect_tools": record.get("protect_tools", False),
        "long_quality": record.get("long_quality", False),
        "prompt_range": record.get("prompt_range"),
        "batch": batch,
        "bf16_requests": count,
        "prompt_shift": shift,
        "kind": record["kind"],
        "resident": record.get("resident", 12),
        "min_steps": record.get("min_steps", 1),
        "nd_tile": record.get("nd_tile"),
        "balance_order": record.get("balance_order", False),
        "state_ids": record.get("state_ids", False),
        "weight_nz": record.get("weight_nz", False),
        "capture_map": record.get("capture_map", False),
        "direct_fia": record.get("direct_fia", False),
        "prefill_span": record.get("prefill_span", False),
        "prefill_tile": record.get("prefill_tile", False),
        "fresh_kv": record.get("fresh_kv", False),
        "paired_kv": record.get("paired_kv", False),
        "chunk": record.get("chunk", record["length"] // 2),
        "align_prefill": record.get("align_prefill", False),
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
            "long_quality",
            "protect_tools",
            "protect_order",
            "holdout_seed",
            "quality_holdout",
            "calibration_peak",
            "batch",
            "resident",
            "reserve_generation",
            "min_steps",
            "nd_tile",
            "balance_order",
            "bf16_requests",
            "prompt_shift",
            "state_ids",
            "weight_nz",
            "capture_map",
            "direct_fia",
            "prefill_span",
            "prefill_tile",
            "fresh_kv",
            "paired_kv",
            "async_nd",
            "chunk",
            "align_prefill",
            "unpad_gdn",
            "compact_static_nd",
        )
    ):
        raise ValueError("Expected matching offline and retrieval suites")
    return results


def task_summary(record):
    """Check three measured pairs and export only aggregate quality and time."""
    if not record["protect_tools"] or not record["long_quality"]:
        raise ValueError("Expected the protected long task suite")
    paths = ("bf16", "fused")
    replay = {}
    seconds = {}
    for path in paths:
        series = record["steady"][path]
        if (
            len(series) != 3
            or len({s["replay"] for s in series}) != 1
            or any(
                s["capture"]
                or s["preemptions"]
                or s["replay"] < 0
                or not 0 < s["seconds"] < math.inf
                for s in series
            )
        ):
            raise ValueError("Unstable task measurements")
        replay[path] = series[0]["replay"]
        seconds[path] = median(s["seconds"] for s in series)
        if not 28 <= record["counts"][path] <= 28 * 256:
            raise ValueError("Invalid generated token count")
    rows = [dict(row, id=i) for i, row in enumerate(record["tasks"])]
    result = summarize(
        dict(
            record,
            kind="offline",
            tasks=rows,
            replay=replay,
        ),
        steady=True,
    )
    expected = {
        "bfcl-offline": 8,
        "tau2-retail-offline": 8,
        "ruler-niah": 6,
        "longbench-offline": 6,
    }
    if (
        not record.get("quality_holdout")
        and not record.get("transfer_suite")
        and {k: v["completed"] for k, v in result["summary"].items()} != expected
    ):
        raise ValueError("Unexpected suite composition")
    result.update(
        kind="task_time",
        mib=record["mib"],
        tokens=record["tokens"],
        counts=record["counts"],
        steady=record["steady"],
        seconds=seconds,
        relative=seconds["bf16"] / seconds["fused"],
    )
    return result


def check_tasks(path):
    rows = [
        json.loads(l.split(" ", 1)[1])
        for l in path.read_text().splitlines()
        if l.startswith("TASK_TIME ")
    ]
    if len(rows) != 1:
        raise ValueError("Expected one complete task measurement")
    return task_summary(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--steady", action="store_true")
    args = p.parse_args()
    for log in args.logs:
        for result in [check_tasks(log)] if args.steady else check(log):
            print(json.dumps(result))
