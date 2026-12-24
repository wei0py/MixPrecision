"""Run and compare serial JiuwenSwarm evaluations with fixed KV precisions."""

import hashlib
import json
import math
import os
import signal
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from agent import Agent, AgentFailure
from evaluate import (
    FP8_KV_DTYPES, POLICY_BITS, REQUESTED_CACHE, STAGE_STATUS, endpoint, interrupt_evaluation, load_items, probe_pools,
    write_json,
)
from model_trace import TraceProxy


PRECISIONS = {"bf16": "baseline", "fp16": "baseline", "int8": "8", "int4": "4",
              **{dtype: dtype for dtype in FP8_KV_DTYPES}}
WARMUP_ITEM = {"id": "warmup", "task": "warmup", "prompt": "请只回复 WARMUP_OK。", "expected": "WARMUP_OK"}


def load_baseline_items(data):
    items = load_items(data, prefer_baseline=True)
    seen = set()
    for item in items:
        identifier = item["id"]
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or identifier in seen:
            raise ValueError(f"基线样本 ID 必须唯一，且为字符串或整数：{identifier!r}")
        seen.add(identifier)
        if not isinstance(item.get("difficulty", "unspecified"), str) or not item["expected"].strip():
            raise ValueError(f"样本 {identifier!r} 的 difficulty 或 expected 无效")
        if "required_tool" in item or "fixture" in item:
            if item.get("required_tool") != "read_file" or not isinstance(item.get("fixture"), str):
                raise ValueError(f"样本 {identifier!r} 需要 read_file 和文本 fixture")
    return items


def normalize(answer):
    return unicodedata.normalize("NFKC", answer).strip()


def run_task(agent, proxy, model, item, repeat):
    with tempfile.TemporaryDirectory(prefix="benchmark-", dir=agent.work_dir) as directory:
        work_dir = Path(directory)
        if "fixture" in item:
            (work_dir / "records.txt").write_text(item["fixture"], encoding="utf-8")
        with proxy.task(item) as (api_base, trace):
            start = time.perf_counter()
            answer = None
            error = None
            try:
                response = agent.solve(item, api_base, model, work_dir=work_dir)
                answer = response["answer"]
                status = "completed" if any(call["status"] == "completed" for call in trace.calls) else "model_error"
            except AgentFailure as failure:
                status, error = failure.status, str(failure)
            seconds = round(time.perf_counter() - start, 6)
            calls = [dict(call) for call in trace.calls]
    answer_match = answer is not None and normalize(answer) == normalize(item["expected"])
    required_tool_ok = trace.tool_verified if trace.required_tool else None
    return {
        "id": item["id"], "repeat": repeat, "task": item["task"],
        "difficulty": item.get("difficulty", "unspecified"),
        "input_chars": len(item["prompt"]),
        "fixture_chars": len(item.get("fixture", "")),
        "answer": answer, "expected": item["expected"], "status": status, "error": error,
        "seconds": seconds, "answer_match": answer_match,
        "task_success": status == "completed" and answer_match and required_tool_ok is not False,
        "required_tool": trace.required_tool, "required_tool_ok": required_tool_ok,
        "tool_result_count": len(trace.tool_results), "model_requests": calls,
    }


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "p50": None, "p95": None}
    return {
        "count": len(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def score(rows):
    attempts = len(rows)
    outcomes = Counter(row["status"] for row in rows)
    calls = [call for row in rows for call in row["model_requests"]]
    completed = [call for call in calls if call["status"] == "completed"]
    usage = [call for call in completed if "prompt_tokens" in call and "completion_tokens" in call]
    tool_tasks = [row for row in rows if row["required_tool"]]
    successes = sum(row["task_success"] for row in rows)
    return {
        "attempts": attempts, "completed": outcomes["completed"], "status_counts": dict(outcomes),
        "completion_rate": outcomes["completed"] / attempts,
        "answer_exact_match": sum(row["answer_match"] for row in rows) / attempts,
        "successful_tasks": successes,
        "task_success_rate": successes / attempts,
        "verified_tool_tasks": sum(row["required_tool_ok"] for row in tool_tasks),
        "tool_tasks": len(tool_tasks),
        "tool_results": sum(row["tool_result_count"] for row in rows),
        "mean_task_latency_seconds": statistics.fmean(row["seconds"] for row in rows),
        "task_latency_seconds": distribution(row["seconds"] for row in rows),
        "completed_task_latency_seconds": distribution(
            row["seconds"] for row in rows if row["status"] == "completed"
        ),
        "model_requests": len(calls), "completed_model_requests": len(completed),
        "model_request_errors": len(calls) - len(completed),
        "model_length_stops": sum(call.get("finish_reason") == "length" for call in completed),
        "model_latency_seconds": distribution(call["seconds"] for call in completed),
        "model_ttft_seconds": distribution(
            call["ttft_seconds"] for call in completed if "ttft_seconds" in call
        ),
        "model_tpot_seconds": distribution(
            call["tpot_seconds"] for call in completed if "tpot_seconds" in call
        ),
        "model_requests_with_usage": len(usage),
        "prompt_tokens": sum(call["prompt_tokens"] for call in usage) if usage else None,
        "completion_tokens": sum(call["completion_tokens"] for call in usage) if usage else None,
    }


def score_by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {group: score(items) for group, items in sorted(groups.items())}


def run_precision(data, out, precision):
    items = load_baseline_items(data)
    repeats = int(os.environ.get("MIXKV_BASELINE_REPEATS", "1"))
    mode = PRECISIONS[precision]
    bits = POLICY_BITS[mode]
    connection = endpoint(bits)
    probes = probe_pools(WARMUP_ITEM, out, mode)
    if probes[str(bits)]["status"] != "decoded":
        print(f"{precision} 解码探测失败，查看 {out / 'probe.json'}", file=sys.stderr)
        return 3

    rows = []
    parent = os.environ["MIXKV_AGENT_DIR"]
    with tempfile.TemporaryDirectory(prefix=f"{precision}-", dir=parent) as directory:
        runtime_dir = Path(directory)
        agent = Agent(Path(os.environ["LOG_DIR"]) / f"jiuwenswarm-{precision}.log", runtime_dir=runtime_dir)
        agent.initialize_runtime()
        with TraceProxy(connection["api_base"], timeout=agent.timeout + 15) as proxy:
            warmup = run_task(agent, proxy, connection["model"], WARMUP_ITEM, 0)
            write_json(out / "warmup.json", warmup)
            start = time.perf_counter()
            with (out / "tasks.jsonl").open("w", encoding="utf-8") as stream:
                for repeat in range(1, repeats + 1):
                    for item in items:
                        row = run_task(agent, proxy, connection["model"], item, repeat)
                        row["requested_precision"] = precision
                        rows.append(row)
                        print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                        print(f"{precision} {repeat}/{repeats} {item['id']}: "
                              f"{row['status']} success={row['task_success']} {row['seconds']:.3f}s", flush=True)
            elapsed = time.perf_counter() - start

    overall = score(rows)
    write_json(out / "metrics.json", {
        "requested_precision": precision, "requested_kv_cache_dtype": REQUESTED_CACHE[mode],
        "model_dtype": os.environ.get("MIXKV_MODEL_DTYPE", "bfloat16"),
        "requested_quantization": os.environ.get("MIXKV_QUANTIZATION") or None,
        "device_group": os.environ.get("MIXKV_STAGE_DEVICE_GROUP") or None,
        "repeats": repeats, "samples": len(items), "warmup_status": warmup["status"],
        "evaluation_wall_seconds": elapsed,
        "successful_tasks_per_second": overall["successful_tasks"] / elapsed,
        "overall": overall, "by_task": score_by(rows, "task"), "by_difficulty": score_by(rows, "difficulty"),
    })
    if not overall["completed"]:
        return 1
    return 0 if overall["completed"] == len(rows) else 4


def compare(reference, candidate):
    reference_rows = {(row["id"], row["repeat"]): row for row in reference}
    pairs = []
    for row in candidate:
        base = reference_rows.get((row["id"], row["repeat"]))
        if base is not None:
            pairs.append((base, row))
    if not pairs:
        return None
    completed = [(base, trial) for base, trial in pairs if base["status"] == trial["status"] == "completed"]
    return {
        "paired_attempts": len(pairs),
        "task_success_delta_pp": 100 * sum(
            trial["task_success"] - base["task_success"] for base, trial in pairs
        ) / len(pairs),
        "regressions": sum(base["task_success"] and not trial["task_success"] for base, trial in pairs),
        "improvements": sum(trial["task_success"] and not base["task_success"] for base, trial in pairs),
        "completed_pairs": len(completed),
        "mean_task_latency_delta_seconds": statistics.fmean(trial["seconds"] - base["seconds"]
                                                          for base, trial in pairs),
        "median_task_latency_delta_seconds": (
            statistics.median(trial["seconds"] - base["seconds"] for base, trial in completed)
            if completed else None
        ),
    }


def fmt(value, spec=".3f"):
    return "—" if value is None else format(value, spec)


def render(report):
    lines = [
        "# JiuwenSwarm 单精度基线", "",
        f"模型 `{report['model']}`，{report['backend']}，TP={report['tensor_parallel_size']}，"
        f"模型计算 dtype={report['model_dtype']}，上下文上限 {report['max_model_len']} tokens。",
        f"评测集 `{report['dataset']}`，{report['samples']} 条，每档重复 {report['repeats']} 次。",
        "", "| 精度 | 请求的 KV dtype | 卡组 | 阶段状态 | 完成 / 尝试 | 答案 EM | 任务成功率 | 正确任务/s |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for precision, status in report["stages"].items():
        metrics = report["precisions"].get(precision)
        requested = REQUESTED_CACHE[PRECISIONS[precision]]
        group = report["device_groups"].get(precision) or "平台分配"
        prefix = f"| {precision.upper()} | `{requested}` | {group} | {STAGE_STATUS[status]} |"
        if metrics is None:
            lines.append(f"{prefix} — | — | — | — |")
            continue
        overall = metrics["overall"]
        lines.append(f"{prefix} {overall['completed']}/{overall['attempts']} | "
                     f"{overall['answer_exact_match']:.1%} | {overall['task_success_rate']:.1%} | "
                     f"{metrics['successful_tasks_per_second']:.3f} |")

    columns = ("| 精度 | 任务 | 成功 / 尝试 | 答案 EM | 工具通过 | Agent 均值 / P50 / P95 秒 | "
               "模型 P50 / P95 秒 | TTFT P50 / P95 毫秒 | TPOT P50 / P95 毫秒 |")
    lines.extend(["", columns, "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for precision, metrics in report["precisions"].items():
        for group, stats in {"全部": metrics["overall"], **metrics["by_task"]}.items():
            delays = []
            for field, scale in (("task_latency_seconds", 1), ("model_latency_seconds", 1),
                                 ("model_ttft_seconds", 1000), ("model_tpot_seconds", 1000)):
                values = stats[field]
                formatted = [fmt(values[p] * scale if values[p] is not None else None) for p in ("p50", "p95")]
                if field == "task_latency_seconds":
                    formatted.insert(0, fmt(stats.get("mean_task_latency_seconds")))
                delays.append(" / ".join(formatted))
            tool = f"{stats['verified_tool_tasks']}/{stats['tool_tasks']}" if stats["tool_tasks"] else "—"
            lines.append(
                f"| {precision.upper()} | {group} | {stats['successful_tasks']}/{stats['attempts']} | "
                f"{stats['answer_exact_match']:.1%} | {tool} | {' | '.join(delays)} |"
            )

    if report["precisions"]:
        lines.extend([
            "", "| 精度 | 模型请求 | 请求异常 | 长度截断 | 有 token 用量的请求 | 输入 / 输出 tokens |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for precision, metrics in report["precisions"].items():
            stats = metrics["overall"]
            lines.append(
                f"| {precision.upper()} | {stats['model_requests']} | {stats['model_request_errors']} | "
                f"{stats['model_length_stops']} | {stats['model_requests_with_usage']} | "
                f"{fmt(stats['prompt_tokens'], 'd')} / {fmt(stats['completion_tokens'], 'd')} |"
            )

    for reference in ("bf16", "fp16"):
        comparison = report[f"vs_{reference}"]
        if not comparison:
            continue
        lines.extend(["", "| 对照 | 配对尝试 | 任务成功率差（百分点） | 双方完成配对 | "
                      "全体配对 Agent 平均耗时差（秒） | 双方完成耗时差中位数（秒） |",
                      "|---|---:|---:|---:|---:|---:|"])
        for precision, stats in comparison.items():
            lines.append(
                f"| {precision.upper()} − {reference.upper()} | {stats['paired_attempts']} | "
                f"{stats['task_success_delta_pp']:+.1f} | {stats['completed_pairs']} | "
                f"{fmt(stats['mean_task_latency_delta_seconds'], '+.3f')} | "
                f"{fmt(stats['median_task_latency_delta_seconds'], '+.3f')} |"
            )
    lines.extend([
        "", "热身与解码探测独立保存。答案 EM 和任务成功率均以全部尝试为分母。",
        "Agent 延迟含 CLI 启动、工具和模型。模型延迟仅汇总完成的 Chat Completions 请求。",
        "TTFT 按首个含生成内容的流式事件计时。TPOT 由首末生成事件和输出 token 数估算。",
        "KV dtype 是服务启动请求值，实际存储类型请核对引擎日志或运行时 trace。",
        f"日志目录 `{report['log_dir']}`。",
    ])
    return "\n".join(lines) + "\n"


def summarize(data, out, stages):
    items = load_baseline_items(data)
    metrics = {}
    rows = {}
    for precision in stages:
        path = out / precision / "metrics.json"
        if path.is_file():
            metrics[precision] = json.loads(path.read_text(encoding="utf-8"))
            with (path.parent / "tasks.jsonl").open(encoding="utf-8") as stream:
                rows[precision] = [json.loads(line) for line in stream]
    comparisons = {"vs_bf16": {}, "vs_fp16": {}}
    for reference in ("bf16", "fp16"):
        if reference in rows:
            for precision, attempts in rows.items():
                if precision != reference:
                    paired = compare(rows[reference], attempts)
                    if paired:
                        comparisons[f"vs_{reference}"][precision] = paired
    devices = os.environ.get("MIXKV_BASELINE_DEVICES")
    parallelism = int(os.environ.get("MIXKV_BASELINE_PARALLELISM", "1"))
    tp = int(os.environ["MIXKV_TP"])
    device_groups = {}
    if devices:
        ids = devices.split(",")
        for index, precision in enumerate(stages):
            first = (index % parallelism) * tp
            device_groups[precision] = ",".join(ids[first:first + tp])
    dataset_snapshot = json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    completed = sum(status in {"completed", "completed_with_errors"} for status in stages.values())
    status = "failed"
    if completed:
        status = "completed" if all(stage == "completed" for stage in stages.values()) else "partial"
    report = {
        "status": status,
        "model": Path(os.environ["MODEL"]).name, "backend": os.environ.get("MIXKV_BACKEND"),
        "tensor_parallel_size": tp,
        "model_dtype": os.environ.get("MIXKV_MODEL_DTYPE", "bfloat16"),
        "requested_quantization": os.environ.get("MIXKV_QUANTIZATION") or None,
        "baseline_parallelism": parallelism, "device_groups": device_groups,
        "max_model_len": int(os.environ["MIXKV_MAX_LEN"]),
        "agent_timeout_seconds": int(os.environ.get("MIXKV_AGENT_TIMEOUT", "180")),
        "tool_call_parser": os.environ.get("MIXKV_TOOL_CALL_PARSER"),
        "dataset": Path(data).name, "dataset_sha256": hashlib.sha256(dataset_snapshot).hexdigest(),
        "samples": len(items), "repeats": int(os.environ.get("MIXKV_BASELINE_REPEATS", "1")),
        "stages": stages, "precisions": metrics, **comparisons,
        "log_dir": os.environ.get("LOG_DIR"),
    }
    if os.environ.get("MIXKV_PROFILE") == "modelarts":
        report["profile"] = "modelarts"
        report["ascend_visible_devices"] = os.environ.get("ASCEND_VISIBLE_DEVICES")
        logical_devices = os.environ.get("MIXKV_LOGICAL_DEVICES")
        report["logical_npu_ids"] = list(map(int, logical_devices.split(","))) if logical_devices else None
    if os.environ.get("MIXKV_AGENT_PRECISION_POLICY"):
        report["jiuwenswarm_precision_policy"] = os.environ["MIXKV_AGENT_PRECISION_POLICY"]
    write_json(out / "report.json", report)
    (out / "report.md").write_text(render(report), encoding="utf-8")
    print(f"基线汇总 {out / 'report.md'}", flush=True)
    return 0 if completed else 1


def main(data, out, operation, *stage_statuses):
    signal.signal(signal.SIGTERM, interrupt_evaluation)
    out = Path(out)
    if operation == "summary":
        stages = dict(entry.split("=", 1) for entry in stage_statuses)
        return summarize(data, out, stages)
    return run_precision(data, out, operation)


if __name__ == "__main__":
    try:
        raise SystemExit(main(*sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Agent 基线评测失败：{error}") from error
