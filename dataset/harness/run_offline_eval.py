#!/usr/bin/env python3
"""Run no-sandbox harness JSONL against an OpenAI-compatible chat endpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import score_item

PRECISIONS = ("bf16", "int8", "int4", "auto")


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    for row in rows:
        if row.get("sandbox"):
            raise SystemExit(f"{path} contains sandbox=true item {row.get('id')}; use dataset/sandbox instead")
    return rows


def complete(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout: float,
    precision: str | None,
    send_precision: bool,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_completion_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if send_precision and precision:
        payload["vllm_xargs"] = {"kv_cache_precision": precision}
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    return body["choices"][0]["message"]["content"] or ""


def evaluate_row(args: argparse.Namespace, row: dict) -> dict[str, Any]:
    precision = args.precision_override or row.get("kv_cache_precision")
    started = time.perf_counter()
    try:
        output = complete(
            args.base_url,
            args.model,
            row["prompt"],
            timeout=args.timeout,
            precision=precision,
            send_precision=args.send_precision,
        )
        result = score_item(row, output)
        result["http_ok"] = True
        result["completed"] = True
    except (HTTPError, URLError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        result = {"id": row["id"], "ok": False, "http_ok": False, "completed": False, "error": str(error)}
    result["seconds"] = round(time.perf_counter() - started, 6)
    result["kv_cache_precision"] = precision if args.send_precision else None
    return result


def summarize(dataset: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = sum(1 for row in results if row.get("completed"))
    ok = sum(1 for row in results if row.get("ok"))
    by_precision: dict[str, dict[str, int]] = {}
    for row in results:
        key = row.get("kv_cache_precision") or "unset"
        bucket = by_precision.setdefault(key, {"count": 0, "completed": 0, "ok": 0})
        bucket["count"] += 1
        bucket["completed"] += int(bool(row.get("completed")))
        bucket["ok"] += int(bool(row.get("ok")))
    return {
        "dataset": dataset,
        "count": len(results),
        "completed": completed,
        "ok": ok,
        "failed": len(results) - ok,
        "completion_rate": round(completed / len(results), 4) if results else 0.0,
        "success_rate": round(ok / len(results), 4) if results else 0.0,
        "by_precision": by_precision,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--send-precision", action="store_true")
    parser.add_argument("--precision-override", choices=PRECISIONS)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    if args.dry_run:
        precisions: dict[str, int] = {}
        for row in rows:
            key = args.precision_override or row.get("kv_cache_precision") or "unset"
            precisions[key] = precisions.get(key, 0) + 1
        print(json.dumps({
            "dataset": str(args.dataset),
            "count": len(rows),
            "sandbox": False,
            "precisions": precisions,
        }, indent=2))
        return
    results: list[dict[str, Any]] = []
    workers = max(1, args.concurrency)
    if workers == 1:
        for row in rows:
            result = evaluate_row(args, row)
            results.append(result)
            print(f"{result['id']}: {'ok' if result.get('ok') else 'fail'}", file=sys.stderr)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate_row, args, row): row["id"] for row in rows}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"{result['id']}: {'ok' if result.get('ok') else 'fail'}", file=sys.stderr)
        results.sort(key=lambda row: str(row.get("id")))
    summary = summarize(str(args.dataset), results)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
