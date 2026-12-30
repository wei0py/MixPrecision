"""Check paired run_budget logs without publishing token IDs or state digests."""

import argparse
import itertools
import json
import statistics
from pathlib import Path


def read(path):
    rows = []
    stats = []
    for line in path.read_text().splitlines():
        if line.startswith("RESULT "):
            rows.append(json.loads(line[7:]))
        if line.startswith("MIXGRAPH "):
            stats.append(json.loads(line[9:]))
    if not rows or [r["run"] for r in rows] != list(range(-1, len(rows) - 1)):
        raise ValueError(f"Invalid round order in {path.name}")
    for r in rows:
        if any(
            r.get(k) != rows[0].get(k)
            for k in (
                "mixed_graph",
                "paged_graph",
                "split_fia",
                "int8_split",
                "fused_map",
                "bf16_chunk",
                "fused_prefill",
                "chunk_graph",
                "distribution_probe",
                "packed_bf16",
                "audit_state",
                "mode",
            )
        ):
            raise ValueError("Graph or precision settings changed within a process")
        if len(r["ids"]) != r["batch"] or any(len(x) != r["tokens"] for x in r["ids"]):
            raise ValueError("Incomplete generation")
    if (rows[0].get("mixed_graph") or rows[0].get("audit_state")) and len(stats) != len(
        rows
    ):
        raise ValueError("Incomplete graph counters")
    if rows[0].get("bf16_chunk") or rows[0].get("fused_prefill"):
        if len(rows) != len(stats):
            raise ValueError("Missing prefill counters")
        current_key, history_key = (
            ("prepared_tokens", "restored_tokens")
            if rows[0].get("fused_prefill")
            else ("chunk_tokens", "history_tokens")
        )
        previous = {}
        for r, counters in zip(rows, stats, strict=True):
            current = counters.get(current_key, 0) - previous.get(current_key, 0)
            history = counters.get(history_key, 0) - previous.get(history_key, 0)
            if (
                r["chunk"] >= r["length"]
                or current != r["length"] * (r["batch"] * 3 // 4)
                or history <= 0
            ):
                raise ValueError("Incomplete INT8 chunk or history coverage")
            previous = counters
    for flag, counter in (("fused_map", "map_updates"), ("split_fia", "extra_calls")):
        if not rows[0].get(flag) or rows[0].get("audit_state"):
            continue
        if not stats or any(
            b.get(counter, 0) <= a.get(counter, 0)
            for a, b in itertools.pairwise(stats[1:])
        ):
            raise ValueError(f"No {counter} in a steady round")
    if rows[0].get("chunk_graph") and len(rows) >= 5:
        steady_pieces(stats)
    return rows, stats


def steady_pieces(stats):
    """Count complete dense stacks within non-decode steps, never as full graphs."""
    if not stats or any(s.get("piece_capture") != 32 for s in stats[1:]):
        raise ValueError("Incomplete chunk capture before steady rounds")
    result = {"prefill": [], "mixed": [], "fallback": []}
    for a, b in itertools.pairwise(stats[1:]):
        rest = b["eager"] - a["eager"]
        for kind in ("prefill", "mixed"):
            delta = b.get("piece_" + kind, 0) - a.get("piece_" + kind, 0)
            if delta <= 0:
                raise ValueError(f"No {kind} segments in a steady round")
            result[kind].append(delta)
            rest -= delta
        if rest < 0:
            raise ValueError("Segment totals exceed non-decode steps")
        result["fallback"].append(rest)
    return result


def steady_tail(stats):
    if not any("tail_replay" in s for s in stats):
        return None
    if not all("tail_capture" in s and "tail_replay" in s for s in stats):
        raise ValueError("Incomplete tail graph counters")
    counts = []
    for prev, cur in itertools.pairwise(stats[1:]):
        if cur["tail_capture"] != prev["tail_capture"]:
            raise ValueError("Tail capture during steady measurement")
        delta = cur["tail_replay"] - prev["tail_replay"]
        if not 0 < delta < cur["replay"] - prev["replay"]:
            raise ValueError("Need both full and tail replays per steady round")
        counts.append(delta)
    return counts


def compare(candidate, reference):
    rows, stats = read(candidate)
    base, ref_stats = read(reference)
    if rows[0].get("prefix_probe") or base[0].get("prefix_probe"):
        raise ValueError("Exclude teacher forcing from timing")
    if rows[0].get("distribution_probe") or base[0].get("distribution_probe"):
        raise ValueError("Exclude distribution probes from timing")
    if not rows[0].get("mixed_graph") or len(rows) != len(base):
        raise ValueError(
            "Need mixed graph results and the same number of control rounds"
        )
    exact = []
    for x, y in zip(rows, base, strict=True):
        if any(
            x.get(k, False) != y.get(k, False)
            for k in (
                "batch",
                "length",
                "tokens",
                "mib",
                "chunk",
                "interleave",
                "audit_state",
            )
        ):
            raise ValueError("Mismatched workloads")
        exact.append(sum(a == b for a, b in zip(x["ids"], y["ids"], strict=True)))
    last = stats[-1]
    if last["capture"] != 1 or not last["replay"]:
        raise ValueError("No validated graph replay")
    out = {"capture": last["capture"], "replays": last["replay"], "exact": exact[1:]}
    if rows[0].get("audit_state"):
        if (
            base[0].get("mixed_graph")
            or base[0]["mode"] != "packed"
            or rows[0].get("paged_graph") != base[0].get("paged_graph")
            or rows[0].get("packed_bf16") != base[0].get("packed_bf16")
        ):
            raise ValueError("State audit requires the same precision in eager mode")
        if rows[0].get("chunk_graph"):
            if (
                last.get("piece_capture") != 32
                or min(last.get("piece_prefill", 0), last.get("piece_mixed", 0)) <= 0
            ):
                raise ValueError("Missing prefill or mixed chunk coverage")
            out["piece_prefill"] = last["piece_prefill"]
            out["piece_mixed"] = last["piece_mixed"]
        if rows[0].get("int8_split"):
            full = last["replay"] - last.get("tail_replay", 0)
            if full <= 0 or last.get("extra_calls", 0) != full * 8:
                raise ValueError("Incomplete INT8 split audit")
            out["split_steps"] = full
        checks = 0
        for info, ref in zip(stats, ref_stats, strict=True):
            lengths = info.get("audit_lengths")
            if lengths != ref.get("audit_lengths") or (
                lengths is not None and len(lengths) != len(info["checks"])
            ):
                raise ValueError("Different sequence lengths during state audit")
            if info["checks"] != ref["checks"] or any(
                set(step) != {"key", "value", "conv", "ssm"} for step in info["checks"]
            ):
                raise ValueError("KV or GDN state mismatch")
            checks += len(info["checks"])
        if (
            checks != last["eligible"]
            or checks < last["replay"]
            or min(exact) != rows[0]["batch"]
        ):
            raise ValueError("Missing state coverage or output mismatch")
        return {**out, "verified_steps": checks}
    if len(rows) < 5:
        raise ValueError("Need at least three steady rounds")
    counts = [b["replay"] - a["replay"] for a, b in itertools.pairwise(stats[1:])]
    if min(counts) <= 0:
        raise ValueError("A steady round did not use the graph")
    tails = steady_tail(stats)
    if base[0].get("mixed_graph"):
        steady_tail(ref_stats)
        if rows[0].get("paged_graph") != base[0].get("paged_graph"):
            raise ValueError("Different graph implementations")
        if ref_stats[-1]["capture"] != 1 or any(
            b["replay"] <= a["replay"] for a, b in itertools.pairwise(ref_stats[1:])
        ):
            raise ValueError("Control graph did not replay in every steady round")
    pieces = steady_pieces(stats) if rows[0].get("chunk_graph") else None
    rates = [r["tps"] for r in rows[2:]]
    control = [r["tps"] for r in base[2:]]
    return {
        **out,
        "exact": exact[2:],
        "steady_replays": counts,
        "steady_tail_replays": tails,
        "steady_pieces": pieces,
        "paged_graph": rows[0].get("paged_graph", False),
        "steady_eager": pieces["fallback"]
        if pieces
        else [b["eager"] - a["eager"] for a, b in itertools.pairwise(stats[1:])]
        if "eager" in last
        else None,
        "tps": rates,
        "control_tps": control,
        "relative": statistics.median(rates) / statistics.median(control),
        "wins": sum(x > y for x, y in zip(rates, control, strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.reference)))
