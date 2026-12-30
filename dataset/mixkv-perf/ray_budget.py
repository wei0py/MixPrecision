"""Run paired mixed KV budget comparisons on a shared-filesystem Ray cluster."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

STEADY = {"steady-short": (320,), "steady-long": (16384, 32768), "steady-load": (4096,)}


def cases(plan="budget"):
    if plan in STEADY:
        return [(n, mode) for n in STEADY[plan] for mode in ("bf16", "packed")]
    if plan == "load":
        return [(4096, mode) for mode in ("bf16", "nd", "packed")]
    if plan == "fuse":
        return [(320, mode) for mode in ("bf16", "old_packed", "packed")]
    if plan == "short":
        return [
            (320, mode) for mode in ("bf16", "old_fixed", "old_packed", "nd", "packed")
        ]
    modes = {
        "budget": ("bf16", "fixed", "nd", "packed"),
        "split": ("old_fixed", "old_packed", "nd", "packed"),
        "repeat": ("bf16", "nd", "packed"),
    }[plan]
    return [(n, mode) for n in (16384, 32768) for mode in modes]


def setup(mode, native_root, previous_root):
    if mode.startswith("old_"):
        return mode[4:], previous_root
    if mode in ("nd", "packed"):
        return ("fixed" if mode == "nd" else "packed"), native_root
    return mode, ""


def workload(plan, batch=16, mib=None, repeats=None):
    """Apply a single budget to every control and candidate in the same plan."""
    if plan in STEADY:
        if repeats is None:
            repeats = 8 if plan == "steady-short" else 5
        if repeats < 4:
            raise ValueError(
                "Steady comparisons need a settling batch and at least three measured batches"
            )
        plan = {
            "steady-short": "short",
            "steady-load": "load",
            "steady-long": "repeat",
        }[plan]
    if batch <= 0 or batch % 4:
        raise ValueError("Batch size must be a positive multiple of four")
    if mib is None:
        mib = 8192 if plan in ("short", "load", "fuse") else 36864
    if repeats is None:
        repeats = {"repeat": 2, "short": 3, "load": 2, "fuse": 3}.get(plan, 1)
    if min(mib, repeats) <= 0:
        raise ValueError("Budget and repetitions must be positive")
    return batch, mib, 32 if plan == "load" else 64, repeats


def run_case(
    length,
    mode,
    model,
    env_file,
    native_root,
    bench,
    previous_root,
    batch,
    mib,
    tokens,
    repeats,
    chunk=8192,
    mlp_graph=False,
):
    import ray

    (device,) = ray.get_runtime_context().get_accelerator_ids()["NPU"]
    engine_mode, root = setup(mode, native_root, previous_root)
    args = [
        bench,
        "--model",
        model,
        "--metrics",
        "--mode",
        engine_mode,
        "--length",
        str(length),
        "--mib",
        str(mib),
        "--batch",
        str(batch),
        "--tokens",
        str(tokens),
        "--repeats",
        str(repeats),
        "--chunk",
        str(chunk),
    ]
    if mlp_graph:
        args.append("--mlp-graph")
    command = """
    source "$1" || exit 1
    export ASCEND_RT_VISIBLE_DEVICES="$2" HF_HUB_OFFLINE=1 MIXKV_ROW_IO=1
    export VLLM_WORKER_MULTIPROC_METHOD=spawn MIXKV_EXPERIMENT_ND=0 MIXKV_VERIFY_ND=0
    if [[ -n "$3" ]]; then
        export PYTHONPATH="$3:$PYTHONPATH" MIXKV_EXPERIMENT_ND=1
    fi
    shift 3
    exec python "$@"
    """
    result = subprocess.run(
        ["bash", "-c", command, "budget", env_file, str(device), root, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [
        json.loads(s[7:]) for s in result.stdout.splitlines() if s.startswith("RESULT ")
    ]
    if [r["run"] for r in rows] != list(range(-1, repeats)) or any(
        r["nd"] != bool(root)
        or r["mode"] != engine_mode
        or r["chunk"] != chunk
        or r["mlp_graph"] != mlp_graph
        or r["batch"] != batch
        or r["mib"] != mib
        or r["length"] != length
        or r["tokens"] != (4 if r["run"] == -1 else tokens)
        for r in rows
    ):
        raise RuntimeError(f"Incomplete {length} {mode} comparison")
    return rows[1:]


def summarize(results):
    for (length, mode), result in results.items():
        row = result.copy()
        ids = row.pop("ids")
        row["variant"] = mode
        if (length, "bf16") in results:
            base = results[length, "bf16"]
            row["exact_vs_bf16"] = sum(
                a == b for a, b in zip(ids, base["ids"], strict=True)
            )
            row["relative_tps"] = row["tps"] / base["tps"]
        older = {"nd": "old_fixed", "packed": "old_packed"}.get(mode)
        if (length, older) in results:
            ref = results[length, older]
            row["exact_vs_previous"] = sum(
                a == b for a, b in zip(ids, ref["ids"], strict=True)
            )
            row["relative_to_previous"] = row["tps"] / ref["tps"]
        yield row


def steady_summary(batches):
    """Drop the first full-length round after warmup. Keep paired, per-process samples."""
    for (length, variant), rows in batches.items():
        base = batches[length, "bf16"]
        kept = rows[1:]
        if len(kept) < 3 or len(rows) != len(base):
            raise ValueError("Missing paired batches")
        for i, (row, ref) in enumerate(zip(rows, base, strict=True)):
            if (
                row["run"] != i
                or ref["run"] != i
                or row["length"] != length
                or any(row[k] != ref[k] for k in ("length", "batch", "tokens", "mib"))
                or any(
                    row.get(k) != base[0].get(k)
                    for k in (
                        "batch",
                        "tokens",
                        "mib",
                        "chunk",
                        "mlp_graph",
                        "graph_requested",
                        "interleave",
                    )
                )
                or len(row["ids"]) != row["batch"]
            ):
                raise ValueError("Mismatched workloads or round order")
        rates = [r["tps"] for r in kept]
        baseline = [r["tps"] for r in base[1:]]
        exact = [
            sum(x == y for x, y in zip(r["ids"], b["ids"], strict=True))
            for r, b in zip(kept, base[1:], strict=True)
        ]
        yield {
            **{k: kept[0][k] for k in ("length", "batch", "tokens", "mib")},
            **{
                k: kept[0][k]
                for k in ("chunk", "mlp_graph", "graph_requested", "interleave")
                if k in kept[0]
            },
            "variant": variant,
            "samples": len(kept),
            "median_tps": statistics.median(rates),
            "min_tps": min(rates),
            "max_tps": max(rates),
            "relative_tps": statistics.median(rates) / statistics.median(baseline),
            "wins": sum(x > y for x, y in zip(rates, baseline, strict=True)),
            "tps": rates,
            "exact_vs_bf16": exact,
            "median_prefill_ms": statistics.median(
                r["timing"]["prefill_ms"] for r in kept
            ),
            "median_decode_ms": statistics.median(
                r["timing"]["decode_ms"] for r in kept
            ),
            "median_queue_ms": statistics.median(r["timing"]["queue_ms"] for r in kept),
            "preemptions": sum(r["timing"]["preemptions"] for r in kept),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument(
        "--env-file",
        required=True,
        type=Path,
        help="Trusted Bash setup for the baseline stack and CANN",
    )
    p.add_argument(
        "--native-root",
        required=True,
        type=Path,
        help="Ascend checkout with native ND patch",
    )
    p.add_argument(
        "--plan",
        choices=("budget", "split", "repeat", "short", "load", "fuse", *STEADY),
        default="budget",
    )
    p.add_argument(
        "--previous-root",
        type=Path,
        help="Native control checkout for split, short or fuse",
    )
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--mlp-graph", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--mib", type=int, help="KV budget per engine in MiB")
    p.add_argument(
        "--repeats",
        type=int,
        help="Full batches after warmup. Steady plans also exclude the first full batch from results.",
    )
    a = p.parse_args()
    if a.chunk < a.batch:
        p.error("Chunk budget must cover a full decode batch")
    if a.plan in ("split", "short", "fuse") and not a.previous_root:
        p.error("--previous-root is required for split, short and fuse")
    try:
        settings = workload(a.plan, a.batch, a.mib, a.repeats)
    except ValueError as error:
        p.error(str(error))
    repeats = settings[-1]
    previous = (
        os.fspath(a.previous_root.resolve(strict=True)) if a.previous_root else ""
    )
    import ray

    ray.init(address="auto")
    if ray.cluster_resources().get("NPU", 0) < 1:
        raise RuntimeError("Ray cluster has no NPU resources")
    job = ray.remote(num_cpus=4, resources={"NPU": 1}, max_retries=0)(run_case)
    paths = [
        os.fspath(p.resolve(strict=True))
        for p in (
            a.model,
            a.env_file,
            a.native_root,
            Path(__file__).with_name("run_budget.py"),
        )
    ]
    runs = {
        key: job.remote(*key, *paths, previous, *settings, a.chunk, a.mlp_graph)
        for key in cases(a.plan)
    }
    batches = ray.get(list(runs.values()))
    if a.plan in STEADY:
        for row in steady_summary(dict(zip(runs, batches, strict=True))):
            print(json.dumps(row), flush=True)
        return
    for iteration in range(repeats):
        results = {k: batch[iteration] for k, batch in zip(runs, batches, strict=True)}
        for row in summarize(results):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
