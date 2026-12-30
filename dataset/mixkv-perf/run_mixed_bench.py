#!/usr/bin/env python3
"""OpenAI-compatible client for MixKV vs vanilla engine-performance datasets.

Vanilla vLLM Bench Serve cannot set per-request kv_cache_precision. This client
sends the same prompts, optionally with vllm_xargs, and records latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for item in payload:
            human = next(turn["value"] for turn in item["conversations"] if turn["from"] == "human")
            gpt = next((turn["value"] for turn in item["conversations"] if turn["from"] == "gpt"), "")
            rows.append({
                "id": item.get("id", f"sg-{len(rows):03d}"),
                "prompt": human,
                "output_tokens": max(16, len(gpt.split()) * 2),
            })
        return rows
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def chat(base_url: str, model: str, row: dict[str, Any], *, send_precision: bool, timeout: float) -> dict[str, Any]:
    expected_tokens = int(row.get("output_tokens") or 64)
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "min_tokens": expected_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    precision = row.get("kv_cache_precision")
    if send_precision and precision:
        payload["vllm_xargs"] = {"kv_cache_precision": precision}
    endpoint = "chat/completions"
    if "prompt_token_ids" in row:
        # The completions API accepts exact token IDs without a chat template.
        endpoint = "completions"
        payload.update(prompt=row["prompt_token_ids"], max_tokens=expected_tokens, add_special_tokens=False)
    else:
        payload.update(messages=[{"role": "user", "content": row["prompt"]}],
                       max_completion_tokens=expected_tokens)
    request = Request(
        f"{base_url.rstrip('/')}/v1/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token = None
    last_token = None
    done = False
    usage: dict[str, Any] = {}
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ValueError(str(chunk["error"]))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if choice.get("finish_reason") == "error":
                    raise ValueError("Stream finished with an error")
                if choice.get("token_ids") or choice.get("text") or delta.get("reasoning") or delta.get("content"):
                    last_token = time.perf_counter()
                    if first_token is None:
                        first_token = last_token
        tokens = usage.get("completion_tokens")
        if "prompt_token_ids" in row and usage.get("prompt_tokens") != len(row["prompt_token_ids"]):
            raise ValueError(f"Unexpected prompt length: {usage.get('prompt_tokens')}")
        if not done or tokens != expected_tokens or first_token is None or last_token is None:
            raise ValueError(f"Incomplete stream: expected {expected_tokens} tokens, got {tokens}")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        return {
            "id": row.get("id"),
            "ok": False,
            "status": error.code,
            "error": detail[:500],
            "kv_cache_precision": precision if send_precision else None,
        }
    except (URLError, TimeoutError, HTTPException, ValueError, KeyError, json.JSONDecodeError) as error:
        return {
            "id": row.get("id"),
            "ok": False,
            "status": None,
            "error": str(error)[:500],
            "kv_cache_precision": precision if send_precision else None,
        }
    ended = time.perf_counter()
    latency = ended - started
    ttft = first_token - started
    tpot = (last_token - first_token) / (tokens - 1) if tokens > 1 else None
    return {
        "id": row.get("id"),
        "ok": True,
        "status": 200,
        "seconds": round(latency, 6),
        "ttft_seconds": round(ttft, 6),
        "tpot_seconds": None if tpot is None else round(tpot, 6),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": tokens,
        "kv_cache_precision": precision if send_precision else None,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in results if row.get("ok")]
    failed = [row for row in results if not row.get("ok")]
    latencies = [row["seconds"] for row in ok]
    ttfts = [row["ttft_seconds"] for row in ok]
    tpots = [row["tpot_seconds"] for row in ok if row.get("tpot_seconds") is not None]
    tokens = sum(row.get("completion_tokens") or 0 for row in ok)
    wall = sum(latencies)
    return {
        "requests": len(results),
        "ok": len(ok),
        "failed": len(failed),
        "completion_tokens": tokens,
        "latency_seconds": {
            "p50": round(percentile(latencies, 0.50), 6),
            "p95": round(percentile(latencies, 0.95), 6),
            "mean": round(statistics.fmean(latencies), 6) if latencies else 0.0,
        },
        "ttft_seconds": {
            "p50": round(percentile(ttfts, 0.50), 6),
            "p95": round(percentile(ttfts, 0.95), 6),
        },
        "tpot_seconds": {
            "p50": round(percentile(tpots, 0.50), 6),
            "p95": round(percentile(tpots, 0.95), 6),
        },
        "approx_output_tokens_per_s": round(tokens / wall, 4) if wall else 0.0,
        "errors": [{"id": row.get("id"), "status": row.get("status"), "error": row.get("error")} for row in failed[:8]],
    }


def prepare_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    if args.precision_override:
        for row in rows:
            row["kv_cache_precision"] = args.precision_override
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = prepare_rows(args)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    if args.schedule and any("arrival_ms" in row for row in rows):
        by_time = sorted(rows, key=lambda row: int(row.get("arrival_ms") or 0))
        origin = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = []
            for row in by_time:
                delay = origin + int(row.get("arrival_ms") or 0) / 1000 - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                futures.append(pool.submit(chat, args.base_url, args.model, row, send_precision=args.send_precision, timeout=args.timeout))
            for future in as_completed(futures):
                results.append(future.result())
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [
                pool.submit(chat, args.base_url, args.model, row, send_precision=args.send_precision, timeout=args.timeout)
                for row in rows
            ]
            for future in as_completed(futures):
                results.append(future.result())
    summary = summarize(results)
    summary["wall_seconds"] = round(time.perf_counter() - started, 6)
    summary["dataset"] = str(args.dataset)
    summary["send_precision"] = args.send_precision
    summary["concurrency"] = args.concurrency
    if summary["wall_seconds"]:
        summary["completed_requests_per_s"] = round(summary["ok"] / summary["wall_seconds"], 4)
        summary["output_tokens_per_s"] = round(summary["completion_tokens"] / summary["wall_seconds"], 4)
    return {"summary": summary, "requests": sorted(results, key=lambda row: str(row.get("id")))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--send-precision", action="store_true", help="Send vllm_xargs.kv_cache_precision (mixkv only)")
    parser.add_argument("--precision-override", choices=("bf16", "int8", "int4", "auto"))
    parser.add_argument("--schedule", action="store_true", help="Honor arrival_ms in burst-schedule.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Load the dataset and exit without sending requests")
    args = parser.parse_args()
    if args.dry_run:
        rows = prepare_rows(args)
        precisions = {}
        for row in rows:
            key = row.get("kv_cache_precision") or "unset"
            precisions[key] = precisions.get(key, 0) + 1
        print(json.dumps({"dataset": str(args.dataset), "count": len(rows), "precisions": precisions}, indent=2))
        return
    report = run(args)
    text = json.dumps(report["summary"], indent=2)
    print(text)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["summary"]["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
