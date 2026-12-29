"""探测模型端点、执行样本评测，并写出阶段报告和实验汇总。"""

import json
import math
import os
import re
import signal
import statistics
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from zipfile import BadZipFile, ZipFile

from agent import Agent


FP8_KV_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "fp8_per_token_head")
POLICY_BITS = {"4": 4, "8": 8, "baseline": 16, **{dtype: dtype for dtype in FP8_KV_DTYPES}}
REQUESTED_CACHE = {"4": "int4_per_token_head", "8": "int8_per_token_head",
                   "baseline": "auto", "route": "INT4 / INT8", **{dtype: dtype for dtype in FP8_KV_DTYPES}}
STAGE_STATUS = {
    "completed": "已完成",
    "completed_with_errors": "部分任务执行失败，已保留评测指标",
    "startup_failed": "服务启动失败，查看对应 kv*.log",
    "probe_failed": "模型解码探测失败，查看任务日志",
    "evaluation_failed": "请求或评测失败，查看任务日志",
    "skipped_device_layout": "未运行，任务无法划分两个设备组",
    "skipped_kv_probe": "未运行，两档 KV 的探测和评测尚未全部完成",
}
RESPONSE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError)


class ModelHTTPError(ValueError):
    def __init__(self, status, detail):
        super().__init__(f"vLLM HTTP {status}：{detail}")
        self.status = status
        self.detail = detail


def load_items(path, *, prefer_baseline=False):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        try:
            with ZipFile(path) as archive:
                names = ("agent-baseline.jsonl", "smoke.jsonl")
                if not prefer_baseline:
                    names = names[::-1]
                for name in names:
                    members = [item for item in archive.infolist()
                               if not item.is_dir() and PurePosixPath(item.filename).name == name]
                    if members:
                        break
                if len(members) != 1:
                    raise ValueError(f"{path} 中应包含唯一的 {names[0]} 或 {names[1]}")
                content = archive.read(members[0]).decode("utf-8-sig")
        except BadZipFile as error:
            raise ValueError(f"无效的 ZIP 数据集：{path}") from error
    else:
        content = path.read_text(encoding="utf-8-sig")

    items = []
    for row_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or "id" not in item or not all(
                isinstance(item.get(field), str) for field in ("task", "risk", "prompt", "expected")
            ):
                raise ValueError("每行必须有 id、task、risk、prompt 和 expected")
        except ValueError as error:
            raise ValueError(f"{path} 第 {row_number} 行：{error}") from error
        items.append(item)
    if not items:
        raise ValueError(f"评测集为空：{path}")
    return items


def route(item):
    return 4 if item["risk"] == "low" and item["task"] == "classify" else 8


def request_json(url, *, payload=None, timeout):
    headers = {"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'local')}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            detail = error.read(2048).decode("utf-8", errors="replace").strip()
        raise ModelHTTPError(error.code, detail or error.reason) from error


def discover_model(api_base):
    result = request_json(f"{api_base}/models", timeout=2)
    model = result["data"][0]["id"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("/v1/models 没有返回有效的模型 ID")
    return model


def endpoint(bits):
    return {"api_base": os.environ[f"MIXKV_API_BASE_{bits}"],
            "model": os.environ[f"MIXKV_MODEL_{bits}"]}


def request_direct(api_base, path, payload, *, retry_context):
    try:
        return request_json(f"{api_base}/{path}", payload=payload, timeout=120), payload["max_tokens"]
    except ModelHTTPError as error:
        detail = error.detail.lower()
        if not retry_context or error.status != 400 or "context length" not in detail:
            raise
        budget = 8
        limit = re.search(r"context length (?:is|of) (\d+)", detail)
        inputs = re.search(r"contains (?:at least )?(\d+) input tokens", detail)
        if limit and inputs:
            budget = min(budget, int(limit[1]) - int(inputs[1]))
        if budget <= 0 or budget >= payload["max_tokens"]:
            raise
        smaller = dict(payload, max_tokens=budget)
        return request_json(f"{api_base}/{path}", payload=smaller, timeout=120), budget


def infer(item, *, api_base, model):
    payload = dict(model=model, temperature=0, max_tokens=32,
                   messages=[dict(role="user", content=item["prompt"])])
    disable_thinking = os.environ.get("MIXKV_DISABLE_THINKING") == "1"
    first = dict(payload, chat_template_kwargs={"enable_thinking": False}) if disable_thinking else payload
    use_dev_profile = os.environ.get("MIXKV_PROFILE") == "dev"
    attempts = [("chat_template" if disable_thinking else "chat", "chat/completions", first)]
    if use_dev_profile:
        if disable_thinking:
            nothink = dict(payload, messages=[dict(role="user", content=item["prompt"] + "\n/nothink")])
            attempts.extend((("chat_nothink", "chat/completions", nothink),
                             ("chat", "chat/completions", payload)))
        completion = dict(model=model, temperature=0, max_tokens=32, prompt=item["prompt"])
        attempts.append(("completion", "completions", completion))

    for index, (variant, path, body) in enumerate(attempts):
        last = index == len(attempts) - 1
        try:
            result, max_tokens = request_direct(api_base, path, body, retry_context=use_dev_profile)
        except ModelHTTPError as error:
            if last or error.status not in {400, 404, 405, 422}:
                raise
            continue
        choice = result["choices"][0]
        message = choice.get("message") or {}
        answer = (message.get("content") or choice.get("text") or "").strip()
        if answer or last:
            break

    usage = result.get("usage") or {}
    response = dict(answer=answer, finish_reason=choice.get("finish_reason"),
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
    if use_dev_profile:
        response.update(request_variant=variant, requested_max_tokens=max_tokens)
    return response


def timed_infer(item, **connection):
    start = time.perf_counter()
    response = infer(item, **connection)
    return dict(response, seconds=round(time.perf_counter() - start, 4))


def summarize(results):
    times = sorted(item["seconds"] for item in results)
    correct = sum(item["correct"] for item in results)
    finish_reasons = [item["finish_reason"] for item in results if item["finish_reason"] is not None]
    requests_by_bits = Counter(item["bits"] for item in results)
    by_task = {}
    for item in results:
        stats = by_task.setdefault(item["task"], {"samples": 0, "correct": 0})
        stats["samples"] += 1
        stats["correct"] += item["correct"]
    return {
        "samples": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "median_seconds": round(statistics.median(times), 4),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "length_stops": finish_reasons.count("length") if finish_reasons else None,
        "requests_by_bits": {str(bits): requests_by_bits[bits] for bits in sorted(requests_by_bits)},
        "exact_match_by_task": dict(sorted(by_task.items())),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_report(out, data, mode, policies, probes, stages=None):
    report = {
        "mode": mode,
        "evaluator": os.environ.get("MIXKV_EVALUATOR", "direct"),
        "model": Path(os.environ.get("MODEL", "qwen")).name,
        "backend": os.environ.get("MIXKV_BACKEND"),
        "tensor_parallel_size": int(os.environ.get("MIXKV_TP", "1")),
        "max_model_len": int(os.environ.get("MIXKV_MAX_LEN", "4096")),
        "dataset": Path(data).name,
        "policies": policies,
        "probes": probes,
    }
    precision_policy = os.environ.get("MIXKV_AGENT_PRECISION_POLICY")
    if precision_policy:
        report["jiuwenswarm_precision_policy"] = precision_policy
    if stages is not None:
        report["stages"] = stages
        report["status"] = (
            "completed" if len(policies) == len(stages) else ("partial" if policies else "failed")
        )
        report["log_dir"] = os.environ.get("MIXKV_EXPERIMENT_LOG_DIR")
    write_json(out / "report.json", report)
    (out / "report.md").write_text(render_report(report), encoding="utf-8")


def render_report(report):
    mode = report["mode"]
    lines = [
        "# 方案一联调报告", "",
        f"模型 `{report['model']}`，后端 `{report['backend']}`，模式 `{mode}`，"
        f"每实例 TP={report['tensor_parallel_size']}，上下文上限 {report['max_model_len']} tokens，"
        f"评测器 `{report['evaluator']}`。",
        "", "| 策略 | 请求的 KV 类型 | 完全匹配 | 延迟中位数（秒） | P95（秒） | 截断数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for policy, stats in report["policies"].items():
        stops = stats["length_stops"] if stats["length_stops"] is not None else "—"
        lines.append(
            f"| {policy} | {REQUESTED_CACHE[policy]} | {stats['correct']}/{stats['samples']} "
            f"({stats['exact_match']:.1%}) | {stats['median_seconds']:.4f} | "
            f"{stats['p95_seconds']:.4f} | {stops} |"
        )
    if "stages" in report:
        lines.extend([
            "", f"服务日志目录 `{report['log_dir']}`。", "",
            "| 阶段 | 状态 |",
            "|---|---|",
        ])
        for stage, status in report["stages"].items():
            lines.append(f"| {stage} | {STAGE_STATUS[status]} |")
    lines.extend([
        "", "每个阶段先发送一条直接解码请求探测对应实例。延迟为后续串行评测的端到端客户端耗时，"
        "JiuwenSwarm 模式包含 Agent 进程启动和运行。P95 采用最近秩法。",
        "", "KV 类型列记录请求值。请核对服务日志中实际启用的后端和缓存类型。",
    ])
    if mode not in {"dual", "experiment", "route"}:
        lines.extend(["", "本次仅运行单实例。双池路由对照仍待执行。"])
    return "\n".join(lines) + "\n"


def summarize_experiment(data, out, stages):
    policies = {}
    probes = {}
    for stage, status in stages.items():
        stage_dir = out / stage
        probe_file = stage_dir / "probe.json"
        if probe_file.is_file():
            probes[stage] = json.loads(probe_file.read_text(encoding="utf-8"))
        if status == "completed":
            report = json.loads((stage_dir / "report.json").read_text(encoding="utf-8"))
            policies.update(report["policies"])
    write_report(out, data, "experiment", policies, probes, stages=stages)
    print(f"汇总报告 {out / 'report.md'}", flush=True)
    return 0 if policies else 1


def probe_pools(sample, out, mode):
    probes = {}
    pool_bits = (4, 8) if mode in {"dual", "route"} else (POLICY_BITS[mode],)
    for bits in pool_bits:
        connection = endpoint(bits)
        try:
            result = infer(sample, **connection)
        except RESPONSE_ERRORS as error:
            probes[str(bits)] = dict(connection, status="failed", error=str(error))
        else:
            probes[str(bits)] = dict(connection, status="decoded", **result)
    write_json(out / "probe.json", probes)
    return probes


def evaluate_policy(items, out, policy, solve):
    results = []
    fixed_bits = POLICY_BITS.get(policy)
    with (out / f"{policy}.jsonl").open("w", encoding="utf-8") as stream:
        for item in items:
            bits = route(item) if fixed_bits is None else fixed_bits
            connection = endpoint(bits)
            response = solve(item, **connection)
            result = dict(id=item["id"], task=item["task"], bits=bits, **connection,
                          expected=item["expected"], correct=response["answer"] == item["expected"],
                          finish_reason=None, prompt_tokens=None, completion_tokens=None)
            result.update(response)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            results.append(result)
    stats = summarize(results)
    print(f"{policy}: {stats['correct']}/{len(items)}", flush=True)
    return stats


def main(data, out, mode, *stage_statuses):
    out = Path(out)
    if mode == "experiment":
        stages = dict(entry.split("=", 1) for entry in stage_statuses)
        return summarize_experiment(data, out, stages)

    items = load_items(data)
    # 先探测直接解码，Agent 初始化或执行失败时仍能保留探测结果。
    probes = probe_pools(items[0], out, mode)
    for bits, probe in probes.items():
        if probe["status"] == "failed":
            print(f"KV{bits} 解码探测失败：{probe['error']}", file=sys.stderr, flush=True)
            return 3

    solve = timed_infer
    if os.environ.get("MIXKV_EVALUATOR") == "jiuwenswarm":
        log_path = Path(os.environ["LOG_DIR"]) / f"jiuwenswarm-{mode}.log"
        solve = Agent(log_path).solve
    policies = ("4", "8", "route") if mode == "dual" else (mode,)
    summaries = {policy: evaluate_policy(items, out, policy, solve) for policy in policies}
    write_report(out, data, mode, summaries, probes)
    return 0


def interrupt_evaluation(signum, frame):
    raise KeyboardInterrupt


def cli(args):
    if len(args) == 2 and args[0] == "--discover-model":
        print(discover_model(args[1]))
        return 0
    signal.signal(signal.SIGTERM, interrupt_evaluation)
    return main(*args)


if __name__ == "__main__":
    try:
        raise SystemExit(cli(sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except RESPONSE_ERRORS as error:
        raise SystemExit(f"评测失败：{error}") from error
