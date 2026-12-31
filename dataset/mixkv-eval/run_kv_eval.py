#!/usr/bin/env python3
"""Run exact-length KV service comparisons. Start the target vLLM server separately."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from client import chat, percentile

COUNTERS = ("num_preemptions", "prefix_cache_hits", "prefix_cache_queries")
GAUGES = ("kv_cache_usage_perc", "num_requests_waiting", "num_requests_running")


def snapshot(text):
    """Sum engine counters and use the busiest engine for gauge peaks."""
    metrics = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name, _, sample = line.rpartition("}")
        if not name:
            name, sample = line.split(maxsplit=1)
        key = name.split("{", 1)[0][5:].removesuffix("_total")
        if key not in COUNTERS + GAUGES:
            continue
        value = float(sample.split()[0])
        if math.isfinite(value):
            old = metrics.get(key, 0)
            metrics[key] = old + value if key in COUNTERS else max(old, value)
    return metrics


def pressure(samples):
    # Never interpret missing instrumentation or counter resets as zero events.
    def delta(key):
        values = [s[key] for s in samples if key in s]
        if (key in samples[0] and key in samples[-1] and
                all(a <= b for a, b in zip(values, values[1:]))):
            return values[-1] - values[0]
        return None

    report = {key: delta(key) for key in COUNTERS}
    for key in GAUGES:
        report[key + "_peak"] = max((s[key] for s in samples if key in s), default=None)
    hits, queries = report["prefix_cache_hits"], report["prefix_cache_queries"]
    report["prefix_hit_rate"] = hits / queries if queries and hits is not None else None
    report["samples"] = sum(bool(s) for s in samples)
    return report


def scrape(base):
    try:
        with urlopen(base + "/metrics", timeout=2) as stream:
            return snapshot(stream.read().decode())
    except (OSError, HTTPException, ValueError, IndexError):
        return {}


def vocabulary(args):
    # Sample ordinary token IDs from this server. No tokenizer or weights needed locally.
    request = Request(args.base_url + "/tokenize", data=json.dumps({
        "model": args.model, "add_special_tokens": False,
        "prompt": "For each record review the result, host, port, status and latency. "
                  "0123456789 alpha beta gamma delta epsilon red blue green new old.",
    }).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=args.timeout) as response:
        ids = list(dict.fromkeys(json.load(response)["tokens"]))
    if len(ids) < 8:
        raise ValueError("Need at least 8 distinct tokenizer IDs")
    return ids


def workload(case, ids, seed, warmup=False):
    rng = random.Random(f"{seed}/{case['input']}/{case['concurrency']}/{case['rate']}/{warmup}")
    prefix = rng.choices(ids, k=case["prefix"])
    for index in range(case["warmup"] if warmup else case["count"]):
        prompt = prefix + rng.choices(ids, k=case["input"] - len(prefix))
        arrival = None
        if case["rate"] and not warmup:
            # A burst releases a group together while preserving the mean offered rate.
            arrival = (index // case["burst"]) * case["burst"] / case["rate"]
        yield {"id": index, "prompt_token_ids": prompt, "output_tokens": case["output"],
               "arrival_s": arrival}


def precision_for_id(policy, request_id):
    """Return the per-request precision for explicit mixed policies."""
    if policy == "mixed":
        return ("bf16", "int8")[request_id % 2]
    if policy == "mixed75":
        return "bf16" if request_id % 4 == 0 else "int8"
    return policy


def precision_assignment(policy, request_ids):
    return [[int(request_id), precision_for_id(policy, int(request_id))]
            for request_id in request_ids]


def precision_digest(policy, request_ids):
    payload = precision_assignment(policy, request_ids)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def precision_counts(policy, count):
    counts = {}
    for request_id in range(count):
        precision = precision_for_id(policy, request_id)
        counts[precision] = counts.get(precision, 0) + 1
    return counts


def send(args, row, origin):
    scheduled = row["arrival_s"]
    policy = precision_for_id(args.policy, row["id"])
    before = time.perf_counter()
    result = chat(args.base_url, args.model, dict(row, kv_cache_precision=policy),
                  send_precision=policy != "native", timeout=args.timeout)
    finish = time.perf_counter() - origin
    # chat() starts timing after serializing the payload. Include serialization
    # and executor queueing in the arrival-relative TTFT for open-loop traffic.
    dispatched = finish - result["seconds"] if result["ok"] else before - origin
    delay = 0 if scheduled is None else max(0, dispatched - scheduled)
    result.update(arrival_s=scheduled, dispatch_delay_s=delay, finish_s=finish)
    if result["ok"]:
        result["arrival_ttft_s"] = result["ttft_seconds"] + delay
        result["arrival_e2e_s"] = finish - scheduled if scheduled is not None else result["seconds"]
        result["slo"] = (result["arrival_ttft_s"] <= args.ttft and
                         result["tpot_seconds"] <= args.tpot)
    else:
        result["slo"] = False
    return result


def summary(results, wall):
    ok = [r for r in results if r["ok"]]
    passed = sum(r["slo"] for r in results)
    def p95(key, rows=ok):
        return percentile([r[key] for r in rows], 0.95) if rows else None

    return {
        "requests": len(results), "completed": len(ok), "failed": len(results) - len(ok),
        "wall_s": wall, "output_tok_s": sum(r["completion_tokens"] for r in ok) / wall,
        "completed_rps": len(ok) / wall, "slo_count": passed,
        "slo_rate": passed / len(results), "goodput_rps": passed / wall,
        "ttft_p95_s": p95("arrival_ttft_s"), "tpot_p95_s": p95("tpot_seconds"),
        "dispatch_p95_s": p95("dispatch_delay_s", results),
        "e2e_p95_s": p95("arrival_e2e_s"),
        "e2e_mean_s": statistics.fmean(r["arrival_e2e_s"] for r in ok) if ok else None,
    }


def run_case(args, case, ids):
    rows = list(workload(case, ids, args.seed))
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    for row in workload(case, ids, args.seed, warmup=True):
        result = send(args, row, 0)
        if not result["ok"]:
            raise ValueError(f"Warmup failed: {result['error']}")

    samples = [scrape(args.base_url)]
    stop = threading.Event()

    def monitor():
        while not stop.wait(args.sample_interval):
            samples.append(scrape(args.base_url))

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=case["concurrency"]) as pool:
            start = time.perf_counter()
            futures = []
            for row in rows:
                if row["arrival_s"] is not None:
                    remaining = start + row["arrival_s"] - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                futures.append(pool.submit(send, args, row, start))
            results = [f.result() for f in futures]
            wall = max(r["finish_s"] for r in results)
    finally:
        stop.set()
        thread.join()
    samples.append(scrape(args.base_url))
    precision_sha = precision_digest(args.policy, [row["id"] for row in rows])
    return {"case": case, "workload_sha256": digest,
            "precision_assignment_sha256": precision_sha,
            "summary": summary(results, wall),
            "pressure": pressure(samples), "requests": results}


def number_list(value, kind=int):
    values = [kind(x) for x in value.split(",")]
    if any(x <= 0 or not math.isfinite(x) for x in values) or len(set(values)) != len(values):
        raise ValueError("expected distinct positive values")
    return values


# Each pair is (prompt, completion). The second number counts against the window.
PROFILES = {
    "sustained": [(4096, 4096)],
    "history": [(n, 1024) for n in (4096, 8192, 16384, 24576, 31744)],
    "generation": [(24576, 8192)],
    "extended64": [(64512, 1024), (57344, 8192)],
}


def plan(args):
    if args.profile:
        if args.contexts is not None or args.output_tokens is not None:
            raise ValueError("--profile sets both --contexts and --output-tokens")
        pairs = PROFILES[args.profile]
    else:
        lengths = number_list(args.contexts if args.contexts is not None else "256")
        pairs = [(n, args.output_tokens if args.output_tokens is not None else 128) for n in lengths]
    sizes = number_list(args.concurrency)
    rates = number_list(args.rates, float) if args.rates else [None]
    if args.prefix < 0 or min(n for n, _ in pairs) - args.prefix < 8:
        raise ValueError("leave at least 8 independent tokens per request")
    if any(out < 2 or n + out > args.max_model_len for n, out in pairs):
        raise ValueError("need >=2 output tokens and input + output <= max_model_len")
    if args.count < max(sizes) or args.burst < 1 or args.count % args.burst:
        raise ValueError("count must cover the concurrency and be divisible by burst")
    if args.burst != 1 and (not args.rates or args.burst > min(sizes)):
        raise ValueError("burst needs --rates and enough client workers")
    if args.warmup < 0 or any(not math.isfinite(v) or v <= 0 for v in
                              (args.ttft, args.tpot, args.timeout, args.sample_interval, args.tp)):
        raise ValueError("invalid threshold, timeout, TP or warmup")
    return [dict(input=n, output=out, prefix=args.prefix, count=args.count,
                 concurrency=c, rate=r, burst=args.burst, warmup=args.warmup)
            for n, out in pairs for c in sizes for r in rates]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="served name")
    p.add_argument("--snapshot", required=True, help="frozen model/tokenizer revision")
    p.add_argument("--hardware", required=True, help="device set and per-device memory budget")
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--build", required=True, help="vLLM, backend and CANN revisions")
    p.add_argument("--config", required=True, help="actual graph, prefix, scheduler and pool settings")
    p.add_argument("--tag", required=True)
    p.add_argument("--policy", required=True,
                   choices=("native", "bf16", "int8", "int4", "auto", "mixed", "mixed75"))
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--profile", choices=PROFILES, help="fixed synthetic input/output pairs, preview with --dry-run")
    p.add_argument("--contexts", help="exact input counts, comma separated (default 256)")
    p.add_argument("--output-tokens", type=int, help="fixed completion length (default 128)")
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--prefix", type=int, default=0, help="tokens shared by all prompts at one point")
    p.add_argument("--concurrency", default="1,4")
    p.add_argument("--rates", help="open-loop offered requests/s, comma separated")
    p.add_argument("--burst", type=int, default=1)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=910)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--ttft", type=float, default=2.0, help="SLO in seconds")
    p.add_argument("--tpot", type=float, default=0.1, help="SLO in seconds")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--sample-interval", type=float, default=0.5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.base_url = args.base_url.rstrip("/")
    try:
        cases = plan(args)
    except ValueError as exc:
        p.error(str(exc))
    meta = {k: getattr(args, k) for k in ("tag", "model", "snapshot", "hardware", "tp", "build",
            "config", "policy", "max_model_len", "ttft", "tpot", "seed", "timeout", "sample_interval")}
    if args.dry_run:
        preview = [dict(case, precision_counts=precision_counts(args.policy, case["count"]))
                   for case in cases]
        print(json.dumps(dict(meta=meta, cases=cases, precision_preview=preview), indent=2))
        return
    if args.output.exists():
        p.error("output exists; choose a fresh file for each run")
    ids = vocabulary(args)
    report = {"version": 1, "meta": meta, "planned": cases, "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        point = run_case(args, case, ids)
        report["runs"].append(point)
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(args.output)
        print(json.dumps([case, point["summary"], point["pressure"]]), flush=True)
    return int(any(point["summary"]["failed"] for point in report["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
