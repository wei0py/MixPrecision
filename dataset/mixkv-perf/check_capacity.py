"""Validate one alternating capacity sweep per log and omit generated tokens."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(rows):
    if len(rows) != 10:
        raise ValueError("Expected warmup, first batch and three steady pairs")

    def config(row):
        return tuple(row[key] for key in ("length", "batch", "mib", "address_rows"))

    length, batch, mib, addresses = config(rows[0])
    capacity = rows[0].get("physical_units", addresses - 1)
    extra = rows[0].get("state_ids", False)
    if type(extra) is not bool or addresses - 1 - capacity != 96 * extra:
        raise ValueError("Inconsistent logical and physical capacity")
    eager = rows[0].get("eager_only", False)
    if any(
        r.get("eager_only", False) != eager or (eager and r["replay"]) for r in rows
    ):
        raise ValueError("Inconsistent graph mode")
    options = {
        k: rows[0].get(k, default)
        for k, default in (
            ("tokens", 96),
            ("nd_tile", None),
            ("unpad_gdn", False),
            ("logical_block", 640),
            ("actual_tile", 128),
            ("reserve_generation", False),
            ("compact_static_nd", False),
            ("chunk", length // 2),
            ("interleave", False),
            ("balance_order", False),
            ("active_limit", 32),
            ("prompt_shift", 0),
            ("bf16_requests", None),
            ("state_ids", False),
            ("weight_nz", False),
            ("capture_map", False),
            ("direct_fia", False),
            ("prefill_span", False),
            ("prefill_tile", False),
            ("fresh_kv", False),
            ("paired_kv", False),
            ("async_nd", False),
            ("align_prefill", False),
            ("physical_units", capacity),
            ("resident", 0),
            ("min_steps", 1),
            ("settle", False),
        )
    }
    if options["fresh_kv"] and not options["prefill_tile"]:
        raise ValueError("Fresh KV requires tiled prefill")
    if options["align_prefill"] and (
        not options["async_nd"] or options["chunk"] != length // 2 + 32
    ):
        raise ValueError("Invalid aligned prefill budget")
    if (extra or options["async_nd"]) and not (
        options["unpad_gdn"]
        and options["reserve_generation"]
        and options["compact_static_nd"]
    ):
        raise ValueError("Expected compact GDN and generation reservation")
    if not 0 <= options["prompt_shift"] < batch:
        raise ValueError("Invalid prompt shift")
    high = options["bf16_requests"]
    if high is not None and (
        type(high) is not int
        or not 0 < high < batch
        or eager
        or options["interleave"]
        or options["balance_order"]
        or not options["compact_static_nd"]
    ):
        raise ValueError("Invalid BF16 group")
    width = options["balance_order"]
    if not isinstance(width, int) or width < 0 or width > batch // 4:
        raise ValueError("Invalid number of BF16 rows per group")
    if options["active_limit"] != 32 and not (
        options["settle"] and 1 <= options["active_limit"] <= batch
    ):
        raise ValueError("Invalid active limit")
    if options["balance_order"] and options["interleave"]:
        raise ValueError("Changed precision assignments during queue balancing")
    if options["tokens"] not in (96, 512, 1024, 2048, 3072, 4096):
        raise ValueError("Unsupported output length")
    if options["nd_tile"] is not None and (
        options["nd_tile"] not in (128, 256, 512)
        or options["actual_tile"] != options["nd_tile"]
        or options["logical_block"] != 1024
        or not options["compact_static_nd"]
    ):
        raise ValueError("Inconsistent ND page geometry")
    for row in rows:
        if any(row.get(k) != rows[0].get(k) for k in options):
            raise ValueError("Changed scheduling or graph settings")
        if not 0 <= row.get("resident_graphs", 0) <= options["resident"]:
            raise ValueError("Resident graph count out of range")
    results = {"bf16": [], "fused": []}
    matches = []
    for run in range(-1, 4):
        pair = rows[2 * (run + 1) : 2 * (run + 2)]
        order = ["bf16", "fused"]
        if (run + batch // 8 + length // 16384) % 2:
            order.reverse()
        for row, path in zip(pair, order):
            if (
                config(row) != config(rows[0])
                or row["run"] != run
                or row["path"] != path
            ):
                raise ValueError("Mismatched workload or order")
            ids = row["ids"]
            if len(ids) != batch or any(
                len(x) != (4 if run < 0 else options["tokens"]) for x in ids
            ):
                raise ValueError("Incomplete generation")
            if not (
                0 < row["seconds"] < math.inf
                and 0
                < row["decode"]
                <= row["active"]
                <= min(batch, options["active_limit"])
                and 0 < row["pages"] <= row["units"] <= capacity
                and 0 <= row["late"] < batch
            ):
                raise ValueError("Invalid timing or occupancy")
            if run > 0:
                results[path].append(row)
        if run > 0:
            matches.append(sum(x == y for x, y in zip(pair[0]["ids"], pair[1]["ids"])))
    report = {
        "length": length,
        "batch": batch,
        "mib": mib,
        "capacity": capacity,
        "exact": matches,
    }
    report.update(options, eager_only=eager)
    for path, series in results.items():
        values = {
            k: [s[k] for s in series]
            for k in (
                "seconds",
                "queue_ms",
                "preemptions",
                "active",
                "decode",
                "pages",
                "units",
                "late",
                "replay",
                "tail_replay",
                "eager",
                "extra_calls",
            )
        }
        if "resident_graphs" in rows[0]:
            for key in ("resident_graphs", "peak_reserved", "prefill_ms", "decode_ms"):
                values[key] = [r[key] for r in series]
        if "last_first_s" in rows[0]:
            for key in ("last_first_s", "tail_s"):
                values[key] = [r[key] for r in series]
        for option, key in (
            ("prefill_span", "span_rows"),
            ("prefill_tile", "tiled_rows"),
            ("fresh_kv", "fresh_rows"),
        ):
            if options[option]:
                counts = [r[key] for r in series]
                active = option == "prefill_span" or path == "fused"
                if (
                    any(not 0 < v <= length * batch for v in counts)
                    if active
                    else any(counts)
                ):
                    raise ValueError("Unexpected prefill coverage")
                if option == "fresh_kv" and any(
                    n < r["tiled_rows"] for n, r in zip(counts, series, strict=True)
                ):
                    raise ValueError("Missing fresh KV coverage for tiled rows")
                if (
                    option == "fresh_kv"
                    and high is not None
                    and any(n > length * (batch - high) for n in counts)
                ):
                    raise ValueError("Fresh KV coverage exceeds INT8 assignment")
                values[key] = counts
        if options["paired_kv"]:
            if (
                not options["capture_map"]
                or not options["direct_fia"]
                or any(
                    not (0 < r["paired_replay"] <= r["replay"])
                    if path == "fused"
                    else r["paired_replay"] != 0
                    for r in series
                )
            ):
                raise ValueError("Unexpected paired KV replay coverage")
            values["paired_replay"] = [r["paired_replay"] for r in series]
        if options["settle"]:
            values["captures"] = [r["capture"] + r["tail_capture"] for r in series]
            if any(values["captures"]) or len(set(values["replay"])) != 1:
                raise ValueError("Unstable decode graph coverage after warmup")
        values["repeat_exact"] = [
            sum(x == y for x, y in zip(series[0]["ids"], s["ids"])) for s in series[1:]
        ]
        values["tps"] = batch * options["tokens"] / median(values["seconds"])
        report[path] = values
    report["relative"] = report["fused"]["tps"] / report["bf16"]["tps"]
    return report


def read_log(log):
    rows = []
    warm = []
    for line in log.read_text().splitlines():
        if line.startswith("CAPACITY "):
            rows.append(json.loads(line[9:]))
        elif line.startswith("SETTLE "):
            if len(rows) != 2:
                raise ValueError("Misplaced settling pair")
            warm.append(json.loads(line[7:]))
    if warm or (rows and rows[0].get("settle")):
        if (
            len(rows) != 10
            or len(warm) != 4
            or not all(r.get("settle") for r in warm + rows)
        ):
            raise ValueError("Missing settling pair")
        for i, row in enumerate(warm):
            ref = rows[2 + i]
            if (
                row.get("min_steps", 1) != ref.get("min_steps", 1)
                or row.get("tokens", 96) != ref.get("tokens", 96)
                or any(
                    row.get(k) != ref.get(k)
                    for k in (
                        "nd_tile",
                        "logical_block",
                        "actual_tile",
                        "unpad_gdn",
                        "state_ids",
                        "physical_units",
                        "bf16_requests",
                    )
                )
                or any(
                    row.get(k, False) != ref.get(k, False)
                    for k in (
                        "reserve_generation",
                        "compact_static_nd",
                        "eager_only",
                        "balance_order",
                        "active_limit",
                        "prompt_shift",
                        "weight_nz",
                        "capture_map",
                        "direct_fia",
                        "prefill_span",
                        "prefill_tile",
                        "fresh_kv",
                        "paired_kv",
                        "async_nd",
                        "align_prefill",
                    )
                )
                or len(row["ids"]) != ref["batch"]
                or any(len(x) != ref.get("tokens", 96) for x in row["ids"])
            ):
                raise ValueError("Incomplete settling generation")
            if row["run"] != -2 - i // 2 or any(
                row[k] != ref[k]
                for k in (
                    "batch",
                    "length",
                    "path",
                    "mib",
                    "resident",
                    "interleave",
                    "chunk",
                    "address_rows",
                )
            ):
                raise ValueError("Mismatched settling pair")
    return rows


def compare(rows, reference):
    """Compare only identical workloads, preserving per-path outputs privately."""
    a, b = summarize(rows), summarize(reference)
    for key in (
        "batch",
        "tokens",
        "length",
        "mib",
        "chunk",
        "interleave",
        "prompt_shift",
        "eager_only",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Reference differs in {key}")
    if a["capacity"] != b["capacity"] and all(
        a[k] == b[k] for k in ("compact_static_nd", "logical_block", "unpad_gdn")
    ):
        raise ValueError("Unexpected change in physical capacity")
    for path in ("bf16", "fused"):
        a[path]["exact_vs_reference"] = [
            sum(x == y for x, y in zip(r["ids"], s["ids"]))
            for r, s in zip(rows, reference)
            if r["path"] == path and r["run"] > 0
        ]
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    reports = []
    for log in args.logs:
        rows = read_log(log)
        reports.append(
            compare(rows, read_log(args.reference))
            if args.reference
            else summarize(rows)
        )
    for item in sorted(reports, key=lambda x: (x["mib"], x["length"], x["batch"])):
        print(json.dumps(item, allow_nan=False))


if __name__ == "__main__":
    main()
