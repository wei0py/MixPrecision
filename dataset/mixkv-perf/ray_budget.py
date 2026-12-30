"""Run paired mixed KV budget comparisons on a shared-filesystem Ray cluster."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def cases(plan="budget"):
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


def run_case(length, mode, model, env_file, native_root, bench, previous_root, repeats):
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
        "8192" if length == 320 else "36864",
        "--tokens",
        "64",
        "--repeats",
        str(repeats),
    ]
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
        r["nd"] != bool(root) or r["mode"] != engine_mode for r in rows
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
        "--plan", choices=("budget", "split", "repeat", "short"), default="budget"
    )
    p.add_argument(
        "--previous-root", type=Path, help="Native control checkout for split or short"
    )
    a = p.parse_args()
    if a.plan in ("split", "short") and not a.previous_root:
        p.error("--previous-root is required for split and short")
    repeats = {"repeat": 2, "short": 3}.get(a.plan, 1)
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
    runs = {key: job.remote(*key, *paths, previous, repeats) for key in cases(a.plan)}
    batches = ray.get(list(runs.values()))
    for iteration in range(repeats):
        results = {k: batch[iteration] for k, batch in zip(runs, batches, strict=True)}
        for row in summarize(results):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
