#!/usr/bin/env python3
"""Run no-sandbox harness tasks through the Pi coding agent."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_offline_eval import load_rows, summarize  # noqa: E402
from score import score_item  # noqa: E402

PRECISIONS = ("bf16", "int8", "int4", "auto")
DEFAULT_PI = ROOT / ".tools" / "node_modules" / ".bin" / "pi"


def find_pi(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("PI_BIN")
    if env:
        return env
    if DEFAULT_PI.is_file():
        return str(DEFAULT_PI)
    found = shutil.which("pi")
    if found:
        return found
    raise SystemExit("Pi agent is not installed. Run bash dataset/harness/install_pi.sh")


def write_pi_config(agent_dir: Path, *, served_model: str, proxy_base: str, context_window: int) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for precision in ("bf16", "int8", "int4", "auto"):
        models.append({
            "id": f"mixkv-{precision}",
            "name": f"mixkv-{precision}",
            "baseUrl": f"{proxy_base.rstrip('/')}/{precision}/v1",
            "contextWindow": context_window,
            "maxTokens": 256,
            "reasoning": False,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "samplingParams": {
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "compat": {
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": False,
                "supportsStrictMode": False,
                "maxTokensField": "max_completion_tokens",
                "thinkingFormat": "qwen-chat-template",
            },
        })
    payload = {
        "providers": {
            "mixkv": {
                "baseUrl": f"{proxy_base.rstrip('/')}/bf16/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "supportsStrictMode": False,
                },
                "models": models,
            }
        }
    }
    # Unique alias ids let Pi select precision; the proxy rewrites `model` to the
    # served vLLM id and injects kv_cache_precision from the URL prefix.
    _ = served_model
    (agent_dir / "models.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps({
        "defaultTools": [],
        "quietStartup": True,
    }, indent=2) + "\n", encoding="utf-8")


def pi_model_name(precision: str | None) -> str:
    if precision in {"bf16", "int8", "int4", "auto"}:
        return f"mixkv/mixkv-{precision}"
    return "mixkv/mixkv-bf16"


def run_pi_task(
    *,
    pi_bin: str,
    agent_dir: Path,
    work_dir: Path,
    prompt: str,
    precision: str | None,
    timeout: float,
) -> tuple[str, str | None, str]:
    env = os.environ.copy()
    env["PI_CODING_AGENT_DIR"] = str(agent_dir)
    env["PI_OFFLINE"] = "1"
    command = [
        pi_bin,
        "--agent-dir", str(agent_dir),
        "--offline",
        "--no-session",
        "--no-tools",
        "--no-extensions",
        "--no-skills",
        "--no-context-files",
        "--thinking", "off",
        "--no-mcp",
        "--system-prompt",
        "Follow the user request exactly. Output only the requested answer, tracking code, ticket id, JSON tool call, or NO_CALL. Do not explain.",
        "--model", pi_model_name(precision),
        "--print",
        prompt,
    ]
    try:
        proc = subprocess.run(
            command,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return stdout.strip(), f"timeout after {timeout}s", stderr.strip()[:800]
    output = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        detail = stderr or output or f"pi exit {proc.returncode}"
        return output, detail[:800], stderr[:800]
    if not output:
        return "", "empty Pi output", stderr[:800]
    return output, None, stderr[:800]


def evaluate_row(args: argparse.Namespace, row: dict, pi_bin: str, work_root: Path) -> dict[str, Any]:
    precision = args.precision_override or row.get("kv_cache_precision") or "bf16"
    task_dir = work_root / str(row["id"])
    task_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    requested = precision if args.send_precision else "bf16"
    output, error, stderr = run_pi_task(
        pi_bin=pi_bin,
        agent_dir=args.agent_dir,
        work_dir=task_dir,
        prompt=row["prompt"],
        precision=requested,
        timeout=args.timeout,
    )
    if error:
        result = {
            "id": row["id"],
            "ok": False,
            "completed": False,
            "error": error,
            "output": output,
            "stderr": stderr,
        }
    else:
        result = score_item(row, output)
        result["completed"] = True
        if stderr:
            result["stderr"] = stderr
    result["seconds"] = round(time.perf_counter() - started, 6)
    result["kv_cache_precision"] = requested
    result["pi_model"] = pi_model_name(requested)
    result["agent"] = "pi"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Served model id from /v1/models")
    parser.add_argument("--proxy-base", default="http://127.0.0.1:8001")
    parser.add_argument("--pi-bin")
    parser.add_argument("--agent-dir", type=Path, default=ROOT / "runtime" / "pi-agent")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runtime" / "pi-harness")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--send-precision", action="store_true")
    parser.add_argument("--precision-override", choices=PRECISIONS)
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    if args.dry_run:
        print(json.dumps({
            "dataset": str(args.dataset),
            "count": len(rows),
            "agent": "pi",
            "pi_bin": str(DEFAULT_PI if DEFAULT_PI.is_file() else "pi"),
        }, indent=2))
        return

    pi_bin = find_pi(args.pi_bin)
    write_pi_config(
        args.agent_dir,
        served_model=args.model,
        proxy_base=args.proxy_base,
        context_window=args.context_window,
    )
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    workers = max(1, args.concurrency)
    if workers == 1:
        for row in rows:
            result = evaluate_row(args, row, pi_bin, args.work_dir)
            results.append(result)
            print(f"{result['id']}: {'ok' if result.get('ok') else 'fail'}", file=sys.stderr)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(evaluate_row, args, row, pi_bin, args.work_dir) for row in rows]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"{result['id']}: {'ok' if result.get('ok') else 'fail'}", file=sys.stderr)
        results.sort(key=lambda row: str(row.get("id")))
    summary = summarize(str(args.dataset), results)
    summary["agent"] = "pi"
    summary["concurrency"] = workers
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    if summary["completed"] != summary["count"]:
        sys.exit(2)
    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
