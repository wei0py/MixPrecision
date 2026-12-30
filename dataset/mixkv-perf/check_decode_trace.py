"""Extract only device timings for full decode steps in the Qwen3.5-4B graph."""

import argparse
import csv
import itertools
import json
import math
from decimal import Decimal
from pathlib import Path


def phase_times(events, next_step):
    """Split one interval at sampler, post-update and next-input device markers."""

    def one(prefix):
        found = [(t, d) for t, d, name in events if name.startswith(prefix)]
        if len(found) != 1:
            raise ValueError(f"Expected one {prefix} marker")
        return found[0]

    sample, _ = one("_categorical_sample_kernel")
    post, duration = one("_scatter_num_accepted_kernel")
    prepare, _ = one("aclnnArange_")
    embedding, _ = one("aclnnEmbedding_")
    if not events[0][0] <= sample <= post < prepare <= embedding < next_step:
        raise ValueError("Out-of-order step markers")
    return {
        "before_sample": float(sample - events[0][0]),
        "sample_and_post": float(post - sample) + duration,
        "post_to_prepare": float(prepare - post) - duration,
        "prepare_to_embedding": float(embedding - prepare),
        "embedding_to_next": float(next_step - embedding),
    }


def summarize(rows, mixed, *, batch=8, phases=False, width=None, int8=None):
    """Use the first GDN convolution of each replay as the step boundary."""
    width = batch if width is None else width
    if int8 is None:
        int8 = batch * 3 // 4 if mixed else 0
    if not 1 <= width <= batch or not 0 <= int8 <= width or (not mixed and int8):
        raise ValueError("Invalid active rows")
    if mixed and (int8 > batch * 3 // 4 or width - int8 > batch // 4):
        raise ValueError("Active rows exceed assigned precision counts")
    groups = (
        int(width > int8) + int(int8 > 0) + int(width == batch and int8 in (18, 24))
    )
    events = [
        (
            Decimal(row["Start Time(us)"].strip()),
            float(row["Duration(us)"]),
            row["Name"],
        )
        for row in rows
    ]
    if any(not t.is_finite() or not math.isfinite(d) or d < 0 for t, d, _ in events):
        raise ValueError("Invalid device timestamp")
    events.sort()
    markers = [i for i, (_, _, name) in enumerate(events) if name == "CausalConv1d"]
    if len(markers) != 6 * 24:
        raise ValueError("Expected six replays of 24 GDN layers")
    boundaries = markers[::24]
    steps = []
    # Ignore the first interval after starting the profiler. The final step is partial.
    for start, end in itertools.pairwise(boundaries[1:]):
        tasks = events[start:end]
        expected = groups * 8
        fia = [d for _, d, name in tasks if name == "FusedInferAttentionScore"]
        if len(fia) != expected:
            raise ValueError("Incomplete attention coverage")
        if sum(name == "_categorical_sample_kernel" for _, _, name in tasks) != 1:
            raise ValueError("Expected exactly one sampling step")
        elapsed = float(events[end][0] - events[start][0])
        if elapsed <= 0:
            raise ValueError("Non-positive decode interval")
        matmul = [d for _, d, name in tasks if "matmul" in name.lower()]
        if not matmul:
            raise ValueError("Missing matmul events")
        steps.append(
            {
                "interval": elapsed,
                **(phase_times(tasks, events[end][0]) if phases else {}),
                "kernels": sum(d for _, d, _ in tasks),
                "matmul": sum(matmul),
                "attention": sum(fia),
                "attention_bf16": sum(fia[::groups]) if width > int8 else 0,
                "attention_int8": sum(fia)
                - (sum(fia[::groups]) if width > int8 else 0),
                "map": sum(d for _, d, name in tasks if name == "_refresh"),
                "gdn": sum(
                    d
                    for _, d, name in tasks
                    if "GatedDeltaRule" in name or name == "CausalConv1d"
                ),
            }
        )
    return {key: [round(r[key], 3) for r in steps] for key in steps[0]}


def check(directory, log, *, phases=False, copies=False):
    info = {}
    pairs = {}
    windows = {}
    counts = {}
    for line in log.read_text().splitlines():
        if not line.startswith("WINDOW "):
            continue
        meta = json.loads(line[7:])
        path = meta.pop("path")
        if "skip" in meta:
            if not 0 <= meta["skip"] < meta["tokens"] - 6:
                raise ValueError("Invalid trace offset")
            windows[path] = {k: meta.pop(k) for k in ("rows", "int8", "replay")}
        window = windows.get(path, {})
        if (
            path in pairs
            or path not in ("bf16", "fused")
            or meta["steps"] != 6
            or window.get("replay", meta.get("replay", 0)) < (6 if window else 18)
        ):
            raise ValueError("Unexpected profile window")
        meta.setdefault("capture_map", False)
        meta.setdefault("weight_nz", False)
        meta.setdefault("async_nd", False)
        meta.setdefault("direct_fia", False)
        if pairs and info != meta:
            raise ValueError("Different workloads")
        info = meta
        files = list((directory / path).rglob("kernel_details.csv"))
        if len(files) != 1:
            raise ValueError("Use a fresh trace directory for each run")
        if copies:
            with files[0].with_name("task_time.csv").open(newline="") as f:
                counts[path] = sum(
                    r["kernel_type"] == "MEMCPY_ASYNC" for r in csv.DictReader(f)
                )
            if not counts[path]:
                raise ValueError("Missing async copy tasks")
        with files[0].open(newline="") as f:
            pairs[path] = summarize(
                csv.DictReader(f),
                path == "fused",
                batch=meta["batch"],
                phases=phases,
                width=window.get("rows"),
                int8=window.get("int8"),
            )
    if len(pairs) != 2:
        raise ValueError("Expected two checked windows")
    if counts:
        info["copies"] = counts
    if windows:
        info["windows"] = windows
    return {**info, **pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--phases", action="store_true")
    parser.add_argument("--copies", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.directory, args.log, phases=args.phases, copies=args.copies),
            allow_nan=False,
        )
    )
