"""Compare native graph logs with matching run_capacity logs without exporting IDs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from check_capacity import read_log, summarize


def compare(native_log, capacity_log):
    lines = native_log.read_text().splitlines()
    rows = [json.loads(line[7:]) for line in lines if line.startswith("NATIVE ")]
    if [r["run"] for r in rows] != [-1, -2, -3, 0, 1, 2, 3]:
        raise ValueError("Missing native warmup, settling or steady runs")
    if not any("ACL graph replay is active" in line for line in lines) or not any(
        "CUDAGraphMode.FULL_DECODE_ONLY" in line for line in lines
    ):
        raise ValueError("Missing native decode graph evidence")
    reference = read_log(capacity_log)
    summary = summarize(reference)
    n, b, t = (summary[k] for k in ("length", "batch", "tokens"))
    if not all(
        summary[k]
        for k in (
            "settle",
            "async_nd",
            "prefill_span",
            "prefill_tile",
            "direct_fia",
            "reserve_generation",
        )
    ) or (
        summary["mib"] != 13312 or summary["chunk"] != n // 2 or summary["interleave"]
    ):
        raise ValueError("Unexpected capacity configuration")
    expected = {
        "dtype": "bfloat16",
        "max_model_len": n + t,
        "block_size": 128,
        "enable_prefix_caching": False,
        "kv_cache_memory_bytes": 13312 << 20,
        "max_num_batched_tokens": n // 2,
        "max_num_seqs": 32,
        "enable_chunked_prefill": True,
    }
    startup = [line for line in lines if "non-default args:" in line]
    if (
        len(startup) != 1
        or "mixed_kv_cache_config" in startup[0]
        or any(f"{k!r}: {v!r}," not in startup[0] for k, v in expected.items())
    ):
        raise ValueError("Unexpected native graph startup configuration")
    if summary["prompt_shift"]:
        raise ValueError("Native graph requires the original prompt order")
    if summary["bf16_requests"] is not None:
        raise ValueError("Native comparison expects the quarter-BF16 queue")
    for r in rows:
        size = 4 if r["run"] == -1 else t
        if (
            (r["length"], r["batch"], r["tokens"], r["balance_order"])
            != (n, b, size, summary["balance_order"])
            or len(r["ids"]) != b
            or any(len(x) != size for x in r["ids"])
            or not 0 < r["seconds"] < math.inf
        ):
            raise ValueError("Native run does not match queue")
    steady = rows[-3:]
    native = {
        k: [r[k] for r in steady]
        for k in ("seconds", "preemptions", "queue_ms", "prefill_ms", "decode_ms")
    }
    native["tps"] = b * t / median(native["seconds"])
    native["repeat_exact"] = [
        sum(x == y for x, y in zip(steady[0]["ids"], r["ids"], strict=True))
        for r in steady[1:]
    ]
    result = {
        "length": n,
        "batch": b,
        "tokens": t,
        "mib": 13312,
        "chunk": n // 2,
        "balance_order": summary["balance_order"],
        "native": native,
    }
    for key in ("bf16", "fused"):
        path = sorted(
            (r for r in reference if r["run"] > 0 and r["path"] == key),
            key=lambda r: r["run"],
        )
        result[key] = {
            "tps": summary[key]["tps"],
            "relative": summary[key]["tps"] / native["tps"],
            "exact_vs_native": [
                sum(x == y for x, y in zip(r["ids"], s["ids"], strict=True))
                for r, s in zip(path, steady, strict=True)
            ],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("capacity", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.native, args.capacity), allow_nan=False))
