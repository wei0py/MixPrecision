"""Check a single-worker KV crossover and report aggregates without token IDs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from run_budget import crossover_order


def records(path):
    counters = None
    for line in path.read_text().splitlines():
        if line.startswith("MIXGRAPH "):
            if counters is not None:
                raise ValueError("Duplicate counters")
            counters = json.loads(line[9:])
        if line.startswith("RESULT "):
            if counters is None:
                raise ValueError("Missing counters")
            yield json.loads(line[7:]), counters
            counters = None
    if counters is not None:
        raise ValueError("Missing result")


def summarize(entries, lengths, reverse=False, int8_split=False):
    """Each graph's counters advance independently, including over output-length changes."""
    entries = iter(entries)
    previous = {}
    workload = None
    for tokens in lengths:
        paths = crossover_order(0, tokens, reverse, int8_split)
        groups = {key: [] for key in paths}
        order = []
        for run in range(-1 if not previous else 0, 4):
            cycle = crossover_order(run, tokens, reverse, int8_split)
            if run > 0:
                order.append(cycle)
            for key in cycle:
                entry = next(entries, None)
                if entry is None:
                    raise ValueError("Incomplete crossover")
                row, counters = entry
                limit = 4 if run < 0 else tokens
                if (row["crossover_path"], row["run"], row["tokens"]) != (
                    key,
                    run,
                    limit,
                ):
                    raise ValueError("Unexpected path, round or length")
                case = tuple(row[k] for k in ("length", "batch", "chunk", "mib"))
                if workload is None:
                    workload = case
                length, batch, chunk, mib = case
                if (
                    case != workload
                    or chunk >= length
                    or row["mode"] != "packed"
                    or not all(
                        row[k]
                        for k in ("mixed_graph", "paged_graph", "nd", "fused_map")
                    )
                    or any(
                        row[k]
                        for k in (
                            "interleave",
                            "chunk_graph",
                            "bf16_chunk",
                            "audit_state",
                        )
                    )
                    or row.get("prefix_probe")
                    or row["split_fia"] != (int8_split and key == "fused")
                    or bool(row.get("int8_split")) != (int8_split and key == "fused")
                    or row["packed_bf16"] != (key == "bf16")
                    or row["fused_prefill"] != (key in ("fused", "unsplit"))
                    or row["timing"]["preemptions"]
                ):
                    raise ValueError("Unexpected execution settings or preemption")
                ids = row["ids"]
                if (
                    len(ids) != batch
                    or any(len(x) != limit for x in ids)
                    or not math.isclose(row["seconds"] * row["tps"], batch * limit)
                ):
                    raise ValueError("Invalid token count or rate")
                old = previous.get(key, {})
                previous[key] = counters

                def delta(field, counters=counters, old=old):
                    return counters.get(field, 0) - old.get(field, 0)

                if key in ("fused", "unsplit"):
                    if (
                        delta("prepared_tokens") != length * (batch * 3 // 4)
                        or delta("restored_tokens") <= 0
                    ):
                        raise ValueError("Incomplete prefill fusion")
                elif delta("prepared_tokens") or delta("restored_tokens"):
                    raise ValueError("Unexpected fusion in control")
                if run <= 0:
                    continue
                if (
                    counters["capture"] != 1
                    or delta("replay") != tokens - 1
                    or delta("map_updates") != tokens - 1
                ):
                    raise ValueError("Incomplete decode graph coverage")
                if int8_split and key == "fused":
                    full = delta("replay") - delta("tail_replay")
                    if full <= 0 or delta("extra_calls") != 8 * full:
                        raise ValueError("Missing INT8 split coverage")
                elif delta("extra_calls"):
                    raise ValueError("Unexpected split in control")
                groups[key].append(row)
        rates = {k: [r["tps"] for r in rows] for k, rows in groups.items()}
        medians = {k: median(v) for k, v in rates.items()}
        comparisons = {}
        for key, control_rows in groups.items():
            if key == "fused":
                continue
            same = []
            first = []
            same_high = []
            for a, b in zip(groups["fused"], control_rows, strict=True):
                diffs = [
                    next(
                        (
                            i + 1
                            for i, (u, v) in enumerate(zip(x, y, strict=True))
                            if u != v
                        ),
                        None,
                    )
                    for x, y in zip(a["ids"], b["ids"], strict=True)
                ]
                same.append(diffs.count(None))
                same_high.append(diffs[: batch // 4].count(None))
                first.append(min((i for i in diffs if i is not None), default=None))
            comparisons[key] = {
                "ratio": medians["fused"] / medians[key],
                "wins": sum(
                    a > b for a, b in zip(rates["fused"], rates[key], strict=True)
                ),
                "exact": same,
                "exact_high": same_high,
                "first_diff": first,
            }
        yield {
            "length": length,
            "batch": batch,
            "tokens": tokens,
            "chunk": chunk,
            "mib": mib,
            "order": order,
            "rates": rates,
            "medians": medians,
            "comparison": comparisons,
            "timing": {k: [r["timing"] for r in rows] for k, rows in groups.items()},
            "steady_replays": tokens - 1,
            "stable": {
                k: all(r["ids"] == rows[0]["ids"] for r in rows)
                for k, rows in groups.items()
            },
        }
    if next(entries, None) is not None:
        raise ValueError("Trailing results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--lengths", nargs="+", type=int, choices=(96, 512, 1024), default=[96]
    )
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--int8-split", action="store_true")
    args = parser.parse_args()
    for result in list(
        summarize(records(args.log), args.lengths, args.reverse_order, args.int8_split)
    ):
        print(json.dumps(result, separators=(",", ":")))
