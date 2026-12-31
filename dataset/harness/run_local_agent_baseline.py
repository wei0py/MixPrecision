#!/usr/bin/env python3
"""Fixed-rule local 24-task BF16 agent baseline with per-round context/trace accounting."""
import argparse, json, math, re, statistics, time, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SYSTEM_PROMPT = (
    "You are a local coding agent. Follow the user request exactly. "
    "Output only the requested answer with no explanation or extra words. "
    "When a task asks you to read a file, call the read_file tool before answering."
)

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the current working directory.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative file path"}},
            "required": ["path"],
        },
    },
}

def normalize(text):
    return unicodedata.normalize("NFKC", text).strip()

def post(url, payload, timeout):
    req = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)

def request_with_retry(url, payload, timeout, max_attempts=2, retry_delay=1.0):
    # Fixed retry rule: retry once after 1s on transport/timeout/429/5xx or invalid JSON response.
    retries = 0
    retry_seconds = 0.0
    errors = []
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        try:
            data = post(url, payload, timeout)
            return data, retries, retry_seconds, errors, time.perf_counter() - started
        except HTTPError as e:
            transient = e.code in (429,) or 500 <= e.code < 600
            detail = f"HTTP {e.code}: {e.read(512).decode('utf-8', 'replace')}"
            if not transient or attempt == max_attempts:
                raise RuntimeError(detail) from e
            errors.append(detail)
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            detail = f"{type(e).__name__}: {e}"
            if attempt == max_attempts:
                raise RuntimeError(detail) from e
            errors.append(detail)
        retries += 1
        retry_seconds += time.perf_counter() - started
        time.sleep(retry_delay)
        retry_seconds += retry_delay
    raise RuntimeError("retry exhausted")

ROUTING_MANIFEST = {}


def task_precision(row):
    if ROUTING_MANIFEST:
        entry = ROUTING_MANIFEST.get(row["id"])
        if entry is None:
            return "bf16", "unknown_task_default_bf16"
        precision = entry.get("precision")
        if precision not in ("bf16", "int8"):
            return "bf16", "invalid_precision_default_bf16"
        return precision, entry.get("reason", "manifest")
    return ARGS.kv_cache_precision, "cli"


def task_work(row):
    prompt = row["prompt"]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    rounds = []
    tool_seconds = 0.0
    tool_results = {}
    required_tool = row.get("required_tool")
    answer = ""
    completed = True
    error = None
    retries = 0
    retry_seconds = 0.0
    model_seconds = 0.0
    max_rounds = 2 if required_tool else 1
    tools = [READ_TOOL] if required_tool else None
    precision, precision_reason = task_precision(row)
    fixture = row.get("fixture")
    with TemporaryDirectory(prefix="agent-baseline-") as td:
        workdir = Path(td)
        if fixture is not None:
            (workdir / "records.txt").write_text(fixture, encoding="utf-8")
        started_task = time.perf_counter()
        try:
            for round_index in range(1, max_rounds + 1):
                payload = {
                    "model": ARGS.model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": 128,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                if tools:
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"
                if precision != "native":
                    payload["vllm_xargs"] = {"kv_cache_precision": precision}
                data, r, rs, errs, call_seconds = request_with_retry(
                    ARGS.base_url.rstrip("/") + "/v1/chat/completions",
                    payload, ARGS.timeout)
                retries += r
                retry_seconds += rs
                model_seconds += call_seconds
                choice = data["choices"][0]
                message = choice.get("message") or {}
                usage = data.get("usage") or {}
                tool_calls = message.get("tool_calls") or []
                round_info = {
                    "round": round_index,
                    "request_id": data.get("id"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "context_tokens_before": usage.get("prompt_tokens"),
                    "context_tokens_after": (
                        (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
                        if usage.get("prompt_tokens") is not None else None
                    ),
                    "finish_reason": choice.get("finish_reason"),
                    "tool_call_count": len(tool_calls),
                    "content": message.get("content"),
                    "retries": r,
                    "kv_cache_precision_sent": (
                        None if precision == "native" else precision
                    ),
                }
                rounds.append(round_info)
                if tool_calls:
                    messages.append({"role": "assistant", "content": message.get("content") or "",
                                     "tool_calls": tool_calls})
                    for call in tool_calls:
                        fn = call.get("function") or {}
                        name = fn.get("name")
                        args_raw = fn.get("arguments") or "{}"
                        try:
                            arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                        except json.JSONDecodeError:
                            arguments = {}
                        call_id = call.get("id") or f"call-{round_index}"
                        t0 = time.perf_counter()
                        if name != "read_file":
                            result = f"ERROR: unsupported tool {name}"
                        else:
                            rel = str(arguments.get("path") or "records.txt")
                            target = (workdir / rel).resolve()
                            if workdir.resolve() not in target.parents and target != workdir.resolve():
                                result = "ERROR: path outside working directory"
                            elif not target.is_file():
                                result = f"ERROR: file not found: {rel}"
                            else:
                                try:
                                    result = target.read_text(encoding="utf-8")
                                except OSError as e:
                                    result = f"ERROR: {e}"
                        tool_seconds += time.perf_counter() - t0
                        tool_results[call_id] = result
                        messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
                    if round_index == max_rounds:
                        completed = False
                        error = "max tool rounds exceeded"
                        break
                    continue
                answer = (message.get("content") or "").strip()
                break
            if not answer and completed:
                completed = False
                error = "empty answer"
        except Exception as e:
            completed = False
            error = str(e)
        total_seconds = time.perf_counter() - started_task
    overhead = max(0.0, total_seconds - model_seconds - tool_seconds - retry_seconds)
    answer_match = normalize(answer) == normalize(row["expected"])
    required_tool_ok = None
    if required_tool:
        expected = row["expected"]
        required_tool_ok = any(expected in content for content in tool_results.values())
    task_success = completed and answer_match and required_tool_ok is not False
    return {
        "id": row["id"],
        "task": row["task"],
        "difficulty": row.get("difficulty", "unspecified"),
        "risk": row.get("risk"),
        "input_chars": len(row["prompt"]),
        "fixture_chars": len(row.get("fixture", "")),
        "answer": answer,
        "expected": row["expected"],
        "answer_match": answer_match,
        "required_tool": required_tool,
        "required_tool_ok": required_tool_ok,
        "routing_precision": precision,
        "routing_reason": precision_reason,
        "completed": completed,
        "task_success": task_success,
        "error": error,
        "rounds": rounds,
        "model_rounds": len(rounds),
        "model_seconds": round(model_seconds, 6),
        "tool_seconds": round(tool_seconds, 6),
        "retry_seconds": round(retry_seconds, 6),
        "retries": retries,
        "precision_consistent_all_rounds": all(
            rd.get("kv_cache_precision_sent") == (None if precision == "native" else precision)
            for rd in rounds
        ),
        "total_seconds": round(total_seconds, 6),
        "overhead_seconds": round(overhead, 6),
    }

def timed_model_seconds_reconcile(rows, trace_log):
    # Parse per-rank-0 mixed_kv_forward records from the server log and map
    # decode/prefill/execution evidence by response request id prefix.
    if not trace_log or not Path(trace_log).is_file():
        return {"available": False, "reason": "trace log missing"}
    forward_records = []
    with open(trace_log, errors="replace") as f:
        for line in f:
            marker = "mixed_kv_forward "
            i = line.find(marker)
            if i < 0:
                continue
            body = line[i + len(marker):].strip()
            try:
                rec = json.loads(body)
            except json.JSONDecodeError:
                continue
            if rec.get("tp_rank", 0) != 0:
                continue
            forward_records.append(rec)
    real = [r for r in forward_records if r.get("requests") and not all(str(x).startswith("_warmup") for x in r["requests"])]
    rounds = [rd for row in rows for rd in row["rounds"]]
    prefix_to_round = {rd["request_id"]: rd for rd in rounds if rd.get("request_id")}
    step_hist = Counter()
    graph_hits = 0
    graph_misses = 0
    fallback_reasons = Counter()
    format_hist = Counter()
    exec_format_hist = Counter()
    max_native_c8_decode_layers = 0
    max_fia_calls = 0
    total_history_gathers = 0
    per_request = defaultdict(lambda: {
        "decode_steps": 0, "prefill_records": 0, "batch_sizes": Counter(),
        "graph_replays": 0, "graph_fallbacks": 0, "fallback_reasons": Counter(),
        "actual_formats": Counter(), "executed_formats": Counter(),
        "native_c8_decode_layers_max": 0, "fia_calls_max": 0,
    })

    def match_prefixes(rids):
        matched = []
        for rid in rids or []:
            for prefix in prefix_to_round:
                if rid == prefix or rid.startswith(prefix + "-"):
                    matched.append((prefix, rid))
                    break
        return matched

    for rec in real:
        matched = match_prefixes(rec.get("requests") or [])
        dec = rec.get("decode") or []
        for prefix, rid in matched:
            st = per_request[prefix]
            fmt = (rec.get("formats") or {}).get(rid)
            if isinstance(fmt, list) and fmt:
                st["actual_formats"][str(fmt[0])] += 1
                format_hist[str(fmt[0])] += 1
            for k, v in (rec.get("executed_formats") or {}).items():
                if v:
                    st["executed_formats"][k] += 1
                    exec_format_hist[k] += 1
            st["native_c8_decode_layers_max"] = max(st["native_c8_decode_layers_max"], int(rec.get("native_c8_decode_layers") or 0))
            st["fia_calls_max"] = max(st["fia_calls_max"], int(rec.get("fia_calls") or 0))
        max_native_c8_decode_layers = max(max_native_c8_decode_layers, int(rec.get("native_c8_decode_layers") or 0))
        max_fia_calls = max(max_fia_calls, int(rec.get("fia_calls") or 0))
        total_history_gathers += int(rec.get("native_c8_history_gathers") or 0)
        if not dec:
            for prefix, _ in matched:
                per_request[prefix]["prefill_records"] += 1
            continue
        decode_matched = match_prefixes(dec)
        if not decode_matched:
            continue
        b = len(dec)
        step_hist[b] += 1
        replayed = bool(rec.get("graph_replayed"))
        if replayed:
            graph_hits += 1
        else:
            graph_misses += 1
            fallback_reasons[rec.get("graph_fallback_reason") or "unknown"] += 1
        reason = rec.get("graph_fallback_reason") or "unknown"
        for prefix, _ in decode_matched:
            st = per_request[prefix]
            st["decode_steps"] += 1
            st["batch_sizes"][b] += 1
            if replayed:
                st["graph_replays"] += 1
            else:
                st["graph_fallbacks"] += 1
                st["fallback_reasons"][reason] += 1
    with_trace = 0
    without_trace = 0
    for prefix, rd in prefix_to_round.items():
        st = per_request.get(prefix)
        if st:
            with_trace += 1
            rd["trace_matched"] = True
            rd["decode_steps"] = st["decode_steps"]
            rd["prefill_records"] = st["prefill_records"]
            rd["decode_batch_sizes"] = {str(k): v for k, v in sorted(st["batch_sizes"].items())}
            rd["graph_replays"] = st["graph_replays"]
            rd["graph_fallbacks"] = st["graph_fallbacks"]
            rd["graph_fallback_reasons"] = dict(sorted(st["fallback_reasons"].items()))
            rd["actual_kv_formats"] = sorted(st["actual_formats"])
            rd["executed_formats"] = sorted(st["executed_formats"])
            rd["native_c8_decode_layers_max"] = st["native_c8_decode_layers_max"]
            rd["fia_calls_max"] = st["fia_calls_max"]
        else:
            without_trace += 1
            rd["trace_matched"] = False
            rd["decode_steps"] = 0
            rd["prefill_records"] = 0
            rd["decode_batch_sizes"] = {}
            rd["graph_replays"] = 0
            rd["graph_fallbacks"] = 0
            rd["graph_fallback_reasons"] = {}
            rd["actual_kv_formats"] = []
            rd["executed_formats"] = []
            rd["native_c8_decode_layers_max"] = 0
            rd["fia_calls_max"] = 0
    for row in rows:
        sizes = Counter()
        for rd in row["rounds"]:
            for k, v in (rd.get("decode_batch_sizes") or {}).items():
                sizes[int(k)] += v
        row["decode_steps"] = sum(sizes.values())
        row["decode_batch_sizes"] = {str(k): v for k, v in sorted(sizes.items())}
        row["max_decode_batch"] = max(sizes) if sizes else 0
        row["graph_replays"] = sum(rd.get("graph_replays", 0) for rd in row["rounds"])
        row["graph_fallbacks"] = sum(rd.get("graph_fallbacks", 0) for rd in row["rounds"])
        row["actual_kv_formats"] = sorted({f for rd in row["rounds"] for f in rd.get("actual_kv_formats", [])})
        row["executed_formats"] = sorted({f for rd in row["rounds"] for f in rd.get("executed_formats", [])})
    return {
        "available": True,
        "trace_forward_records_rank0": len(forward_records),
        "real_forward_records_rank0": len(real),
        "requests_with_trace": with_trace,
        "requests_without_trace": without_trace,
        "decode_step_batch_histogram": {str(k): v for k, v in sorted(step_hist.items())},
        "graph_replays": graph_hits,
        "graph_fallbacks": graph_misses,
        "graph_fallback_reasons": dict(sorted(fallback_reasons.items())),
        "actual_kv_formats_histogram": dict(sorted(format_hist.items())),
        "executed_formats_histogram": dict(sorted(exec_format_hist.items())),
        "max_native_c8_decode_layers": max_native_c8_decode_layers,
        "max_fia_calls": max_fia_calls,
        "total_history_gathers": total_history_gathers,
    }

def summarize(rows, trace_summary, meta):
    n = len(rows)
    completed = sum(r["completed"] for r in rows)
    success = sum(r["task_success"] for r in rows)
    def dist(vals):
        vals = sorted(vals)
        if not vals: return {"count": 0, "mean": None, "p50": None, "p95": None}
        return {"count": len(vals), "mean": round(statistics.fmean(vals), 6),
                "p50": round(statistics.median(vals), 6),
                "p95": round(vals[math.ceil(0.95 * len(vals)) - 1], 6)}
    by_task = {}
    for task in sorted(set(r["task"] for r in rows)):
        items = [r for r in rows if r["task"] == task]
        by_task[task] = {
            "count": len(items), "completed": sum(r["completed"] for r in items),
            "task_success": sum(r["task_success"] for r in items),
            "answer_match": sum(r["answer_match"] for r in items),
            "mean_total_seconds": round(statistics.fmean(r["total_seconds"] for r in items), 6),
        }
    by_difficulty = {}
    for diff in ["easy", "medium", "hard"]:
        items = [r for r in rows if r["difficulty"] == diff]
        if items:
            by_difficulty[diff] = {
                "count": len(items), "completed": sum(r["completed"] for r in items),
                "task_success": sum(r["task_success"] for r in items),
                "mean_total_seconds": round(statistics.fmean(r["total_seconds"] for r in items), 6),
            }
    contexts = []
    for r in rows:
        for rd in r["rounds"]:
            if rd.get("context_tokens_after") is not None:
                contexts.append(rd["context_tokens_after"])
    return {
        **meta,
        "count": n, "completed": completed, "task_success": success,
        "answer_match": sum(r["answer_match"] for r in rows),
        "completion_rate": round(completed / n, 4) if n else 0,
        "success_rate": round(success / n, 4) if n else 0,
        "model_requests": sum(r["model_rounds"] for r in rows),
        "retries": sum(r["retries"] for r in rows),
        "mean_total_seconds": round(statistics.fmean(r["total_seconds"] for r in rows), 6) if n else None,
        "total_seconds_distribution": dist([r["total_seconds"] for r in rows]),
        "model_seconds_total": round(sum(r["model_seconds"] for r in rows), 6),
        "tool_seconds_total": round(sum(r["tool_seconds"] for r in rows), 6),
        "retry_seconds_total": round(sum(r["retry_seconds"] for r in rows), 6),
        "overhead_seconds_total": round(sum(r["overhead_seconds"] for r in rows), 6),
        "model_seconds_distribution": dist([r["model_seconds"] for r in rows]),
        "tool_seconds_distribution": dist([r["tool_seconds"] for r in rows if r["required_tool"]]),
        "context_tokens_after_distribution": dist(contexts),
        "by_task": by_task,
        "by_difficulty": by_difficulty,
        "routing_precision_counts": dict(Counter(r.get("routing_precision", "unspecified") for r in rows)),
        "precision_consistent_all_rounds": all(r.get("precision_consistent_all_rounds", True) for r in rows),
        "by_routing_precision": {
            p: {
                "count": sum(1 for r in rows if r.get("routing_precision") == p),
                "completed": sum(1 for r in rows if r.get("routing_precision") == p and r["completed"]),
                "task_success": sum(1 for r in rows if r.get("routing_precision") == p and r["task_success"]),
                "mean_total_seconds": (
                    round(statistics.fmean(r["total_seconds"] for r in rows if r.get("routing_precision") == p), 6)
                    if any(r.get("routing_precision") == p for r in rows) else None
                ),
            }
            for p in sorted(set(r.get("routing_precision", "unspecified") for r in rows))
        },
        "trace": trace_summary,
    }

def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--trace-log", default="")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--kv-cache-precision", choices=["native", "bf16", "int8"], default="native")
    p.add_argument("--routing-manifest", type=Path, default=None)
    ARGS = p.parse_args()
    global ROUTING_MANIFEST
    ROUTING_MANIFEST = {}
    routing_manifest_sha256 = None
    if ARGS.routing_manifest is not None:
        raw_manifest = ARGS.routing_manifest.read_bytes()
        import hashlib
        routing_manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        manifest = json.loads(raw_manifest)
        ROUTING_MANIFEST = manifest["tasks"]
    dataset = [json.loads(line) for line in ARGS.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    if ARGS.concurrency <= 1:
        for row in dataset:
            r = task_work(row)
            results.append(r)
            print(f"{r['id']}: completed={r['completed']} success={r['task_success']} {r['total_seconds']:.3f}s", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=ARGS.concurrency) as ex:
            futs = {ex.submit(task_work, row): row["id"] for row in dataset}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(f"{r['id']}: completed={r['completed']} success={r['task_success']} {r['total_seconds']:.3f}s", flush=True)
        results.sort(key=lambda r: [x["id"] for x in dataset].index(r["id"]))
    trace_summary = timed_model_seconds_reconcile(results, ARGS.trace_log)
    meta = {
        "dataset": str(ARGS.dataset),
        "model": ARGS.model,
        "base_url": ARGS.base_url,
        "concurrency": ARGS.concurrency,
        "tag": ARGS.tag,
        "retry_rule": "one retry after 1s on transport/timeout/429/5xx/invalid JSON",
        "max_model_rounds": "2 for tool tasks, 1 otherwise",
        "max_tokens": 128,
        "temperature": 0,
        "kv_cache_precision": ARGS.kv_cache_precision,
        "routing_manifest": str(ARGS.routing_manifest) if ARGS.routing_manifest else None,
        "routing_manifest_sha256": routing_manifest_sha256,
    }
    summary = summarize(results, trace_summary, meta)
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    ARGS.output.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
