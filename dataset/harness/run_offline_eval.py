#!/usr/bin/env python3
"""Run no-sandbox harness JSONL against an OpenAI-compatible chat endpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import score_item


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    for row in rows:
        if row.get("sandbox"):
            raise SystemExit(f"{path} contains sandbox=true item {row.get('id')}; use dataset/sandbox instead")
    return rows


def complete(base_url: str, model: str, prompt: str, *, timeout: float, precision: str | None, send_precision: bool) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_completion_tokens": 256,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--send-precision", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    if args.dry_run:
        print(json.dumps({"dataset": str(args.dataset), "count": len(rows), "sandbox": False}, indent=2))
        return
    results = []
    for row in rows:
        try:
            output = complete(
                args.base_url, args.model, row["prompt"],
                timeout=args.timeout, precision=row.get("kv_cache_precision"),
                send_precision=args.send_precision,
            )
            result = score_item(row, output)
            result["http_ok"] = True
        except (HTTPError, URLError, TimeoutError, KeyError, IndexError, TypeError) as error:
            result = {"id": row["id"], "ok": False, "http_ok": False, "error": str(error)}
        results.append(result)
        print(f"{result['id']}: {'ok' if result.get('ok') else 'fail'}", file=sys.stderr)
    ok = sum(1 for row in results if row.get("ok"))
    summary = {"dataset": str(args.dataset), "count": len(results), "ok": ok, "failed": len(results) - ok}
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
