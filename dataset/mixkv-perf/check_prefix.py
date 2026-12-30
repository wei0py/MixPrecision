"""Compare fixed-prefix diagnostics for request 1 without publishing token IDs."""

import argparse
import json
from pathlib import Path

from prefix_probe import read_prefix


def read_trace(path, reference):
    traces = []
    rows = []
    graphs = []
    for line in path.read_text().splitlines():
        if line.startswith("PREFIX "):
            traces.append(json.loads(line[7:]))
        if line.startswith("RESULT "):
            rows.append(json.loads(line[7:]))
        if line.startswith("MIXGRAPH "):
            graphs.append(json.loads(line[9:]))
    if len(traces) != 1 or [r["run"] for r in rows] != [-1, 0] or len(graphs) != 2:
        raise ValueError("Incomplete fixed-prefix run")
    trace = traces[0]
    r = rows[-1]
    if (
        not r["prefix_probe"]
        or len(trace) != 770
        or r["tokens"] != 770
        or any(x[:769] != y[:769] for x, y in zip(r["ids"], reference, strict=True))
        or trace[-1]["greedy"] != r["ids"][0][769]
    ):
        raise ValueError("Not the same prefix or target")
    return trace, r, graphs[-1]


def first_diff(a, b, field):
    return next(
        (
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True), 1)
            if x[field] != y[field]
        ),
        None,
    )


def compare(source, logs):
    reference = read_prefix(source)
    runs = {name: read_trace(path, reference) for name, path in logs.items()}
    control = runs["bf"][0]
    if [r["greedy"] for r in control] != reference[0]:
        raise ValueError("BF16 control failed to reproduce recorded sequence")
    out = {}
    for name, (trace, row, stats) in runs.items():
        if (
            row["packed_bf16"] != (name in ("bf", "group", "early", "both"))
            or row["fused_prefill"] != (name == "mixed")
            or (stats.get("extra_calls", 0) > 0) != (name in ("group", "both"))
            or (stats.get("early_calls", 0) > 0) != (name in ("early", "both"))
        ):
            raise ValueError("Unexpected control configuration")
        target = trace[-1]
        first, second = target["scores"]
        out[name] = {
            "first_hidden_diff": first_diff(trace, control, "hidden"),
            "first_greedy_diff": first_diff(trace, control, "greedy"),
            "hidden_vs_mixed": first_diff(trace, runs["mixed"][0], "hidden"),
            "same_hidden_steps": sum(
                x["hidden"] == y["hidden"] for x, y in zip(trace, control, strict=True)
            ),
            "same_target": target["greedy"] == reference[0][-1],
            "same_as_mixed": target["greedy"] == runs["mixed"][0][-1]["greedy"],
            "top_two_match": set(target["top"]) == set(control[-1]["top"]),
            "top_gap": first - second,
            "reference_deficit": first - target["reference"],
            "target_row": target["row"],
            "early_calls": stats.get("early_calls", 0),
            "extra_calls": stats.get("extra_calls", 0),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    names = ("bf", "group", "mixed", "original", "early", "both")
    for name in names:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.source, {k: getattr(args, k) for k in names})))
