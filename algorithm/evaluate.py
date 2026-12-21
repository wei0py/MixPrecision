import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


POLICY_BITS = {"4": 4, "8": 8, "baseline": 16}
REQUESTED_CACHE = {"4": "int4_per_token_head", "8": "int8_per_token_head",
                   "baseline": "auto", "route": "INT4 / INT8"}
STAGE_STATUS = {
    "completed": "已完成",
    "startup_failed": "服务启动失败，查看对应 kv*.log",
    "evaluation_failed": "请求或评测失败，查看任务日志",
    "skipped_device_layout": "未运行，任务无法划分两个设备组",
    "skipped_kv_probe": "未运行，两档 KV 尚未全部通过探测",
}


def load_items(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        try:
            with ZipFile(path) as archive:
                members = [item for item in archive.infolist()
                           if not item.is_dir() and PurePosixPath(item.filename).name == "smoke.jsonl"]
                if len(members) != 1:
                    raise ValueError(f"{path} 中应恰好包含一个 smoke.jsonl")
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


def infer(item, bits):
    payload = dict(model="qwen", temperature=0, max_tokens=32,
                   messages=[dict(role="user", content=item["prompt"])])
    if os.environ.get("MIXKV_DISABLE_THINKING") == "1":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        f"http://127.0.0.1:{8000 + bits}/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    seconds = time.perf_counter() - start
    choice = result["choices"][0]
    answer = (choice["message"].get("content") or "").strip()
    usage = result.get("usage") or {}
    return dict(id=item["id"], task=item["task"], bits=bits, answer=answer,
                expected=item["expected"], correct=answer == item["expected"],
                seconds=round(seconds, 4), finish_reason=choice.get("finish_reason"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"))


def summarize(results):
    times = sorted(item["seconds"] for item in results)
    correct = sum(item["correct"] for item in results)
    return {
        "samples": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "median_seconds": round(statistics.median(times), 4),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "length_stops": sum(item["finish_reason"] == "length" for item in results),
        "requests_by_bits": {
            str(bits): sum(item["bits"] == bits for item in results)
            for bits in sorted({item["bits"] for item in results})
        },
        "exact_match_by_task": {
            task: {
                "samples": sum(item["task"] == task for item in results),
                "correct": sum(item["task"] == task and item["correct"] for item in results),
            }
            for task in sorted({item["task"] for item in results})
        },
    }


def write_report(out, data, mode, policies, stages=None):
    report = {
        "mode": mode,
        "model": Path(os.environ.get("MODEL", "qwen")).name,
        "backend": os.environ.get("MIXKV_BACKEND"),
        "tensor_parallel_size": int(os.environ.get("MIXKV_TP", "1")),
        "max_model_len": int(os.environ.get("MIXKV_MAX_LEN", "4096")),
        "dataset": Path(data).name,
        "policies": policies,
    }
    if stages is not None:
        report["stages"] = stages
        report["status"] = (
            "completed" if len(policies) == len(stages) else ("partial" if policies else "failed")
        )
        report["log_dir"] = os.environ.get("MIXKV_EXPERIMENT_LOG_DIR")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    lines = [
        "# 方案一联调报告", "",
        f"模型 `{report['model']}`，后端 `{report['backend']}`，模式 `{mode}`，"
        f"每实例 TP={report['tensor_parallel_size']}，上下文上限 {report['max_model_len']} tokens。",
        "", "| 策略 | 请求的 KV 类型 | 完全匹配 | 延迟中位数（秒） | P95（秒） | 截断数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for policy, stats in policies.items():
        lines.append(
            f"| {policy} | {REQUESTED_CACHE[policy]} | {stats['correct']}/{stats['samples']} "
            f"({stats['exact_match']:.1%}) | {stats['median_seconds']:.4f} | "
            f"{stats['p95_seconds']:.4f} | {stats['length_stops']} |"
        )
    if stages is not None:
        lines.extend([
            "", f"服务日志目录 `{report['log_dir']}`。", "",
            "| 阶段 | 状态 |",
            "|---|---|",
        ])
        for stage, status in stages.items():
            lines.append(f"| {stage} | {STAGE_STATUS[status]} |")
    lines.extend([
        "", "每个阶段先预热对应实例。延迟为后续串行请求的客户端总耗时，"
        "P95 采用最近秩法。任务使用小样本联调，吞吐和量化收益需要正式实验测量。",
        "", "KV 类型列记录请求值。请核对服务日志中实际启用的后端和缓存类型。",
    ])
    if mode not in {"dual", "experiment", "route"}:
        lines.extend(["", "本次仅运行单实例。双池路由对照仍待执行。"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(data, out, mode, *stage_statuses):
    out = Path(out)
    if mode == "experiment":
        stages = dict(entry.split("=", 1) for entry in stage_statuses)
        policies = {}
        for stage, status in stages.items():
            if status == "completed":
                report = json.loads((out / stage / "report.json").read_text(encoding="utf-8"))
                policies.update(report["policies"])
        write_report(out, data, mode, policies, stages=stages)
        print(f"汇总报告 {out / 'report.md'}", flush=True)
        return 0 if policies else 1

    items = load_items(data)
    for bits in ((4, 8) if mode in {"dual", "route"} else (POLICY_BITS[mode],)):
        infer(items[0], bits)
    summaries = {}
    for policy in (["4", "8", "route"] if mode == "dual" else [mode]):
        results = []
        fixed_bits = POLICY_BITS.get(policy)
        with (out / f"{policy}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                bits = route(item) if fixed_bits is None else fixed_bits
                result = infer(item, bits)
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                results.append(result)
        summaries[policy] = summarize(results)
        print(f"{policy}: {summaries[policy]['correct']}/{len(items)}", flush=True)
    write_report(out, data, mode, summaries)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
