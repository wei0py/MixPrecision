"""Run the eight 16K/32K budget comparisons on a shared-filesystem Ray cluster."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def cases():
    return [
        (n, mode) for n in (16384, 32768) for mode in ("bf16", "fixed", "nd", "packed")
    ]


def run_case(length, mode, model, env_file, native_root, bench):
    import ray

    (device,) = ray.get_runtime_context().get_accelerator_ids()["NPU"]
    args = [
        bench,
        "--model",
        model,
        "--metrics",
        "--mode",
        "fixed" if mode == "nd" else mode,
        "--length",
        str(length),
        "--mib",
        "36864",
        "--tokens",
        "64",
        "--repeats",
        "1",
    ]
    # Use the original engine for controls. Only the two native jobs use the new checkout.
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
    root = native_root if mode in ("packed", "nd") else ""
    result = subprocess.run(
        ["bash", "-c", command, "budget", env_file, str(device), root, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [
        json.loads(s[7:]) for s in result.stdout.splitlines() if s.startswith("RESULT ")
    ]
    if [r["run"] for r in rows] != [-1, 0] or rows[-1]["nd"] != bool(root):
        raise RuntimeError(f"Incomplete {length} {mode} comparison")
    return rows[-1]


def summarize(results):
    for length in (16384, 32768):
        base = results[length, "bf16"]
        for n, mode in cases():
            if n != length:
                continue
            row = results[n, mode].copy()
            ids = row.pop("ids")
            row["exact_vs_bf16"] = sum(
                a == b for a, b in zip(ids, base["ids"], strict=True)
            )
            row["relative_tps"] = row["tps"] / base["tps"]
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
    a = p.parse_args()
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
    runs = {key: job.remote(*key, *paths) for key in cases()}
    for row in summarize(dict(zip(runs, ray.get(list(runs.values())), strict=True))):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
