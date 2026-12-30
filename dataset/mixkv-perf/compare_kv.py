#!/usr/bin/env python3
"""Compare matched KV service runs or task-level reports. First file is the baseline."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from run_mixed_bench import percentile


def ratio(x, y):
    return x / y if x is not None and y else None


def table(rows):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    def line(items):
        return "| " + " | ".join(map(cell, items)) + " |"

    return "\n".join([line(rows[0]), line(["---"] * len(rows[0]))] + [line(r.values()) for r in rows])


def compare_engine(reports):
    baseline = reports[0]
    output = []
    for data in reports:
        if data["version"] != 1 or not data["runs"]:
            raise ValueError("unsupported or empty report")
        meta = data["meta"]
        for key, value in baseline["meta"].items():
            if key not in {"tag", "policy", "build", "config"} and meta[key] != value:
                raise ValueError(f"incompatible engine field: {key}")
        if data["planned"] != baseline["planned"] or [p["case"] for p in data["runs"]] != data["planned"]:
            raise ValueError("unmatched or incomplete sweep")
        for ref, run in zip(baseline["runs"], data["runs"]):
            if run["workload_sha256"] != ref["workload_sha256"]:
                raise ValueError("different requests or arrival times")
            case = run["case"]
            s, b, metrics = run["summary"], ref["summary"], run["pressure"]
            if len(run["requests"]) != case["count"] or s["requests"] != case["count"]:
                raise ValueError("incomplete request accounting")
            # A failed/OOM arm may still be useful for goodput, never a speedup claim.
            clean = not (s["failed"] or b["failed"])
            output.append({
                "arm": meta["tag"], "policy": meta["policy"], "in": case["input"],
                "out": case["output"], "c": case["concurrency"], "rps": case["rate"],
                "ok/n": f"{s['completed']}/{s['requests']}", "tok/s": s["output_tok_s"],
                "speed×": ratio(s["output_tok_s"], b["output_tok_s"]) if clean else None,
                "TTFT95_s": s["ttft_p95_s"], "TPOT95_s": s["tpot_p95_s"],
                "E2E95_s": s["e2e_p95_s"], "dispatch95_s": s["dispatch_p95_s"],
                "SLO%": s["slo_rate"] * 100, "good/s": s["goodput_rps"],
                "good×": ratio(s["goodput_rps"], b["goodput_rps"]),
                "KVpeak": metrics["kv_cache_usage_perc_peak"],
                "preempt": metrics["num_preemptions"], "wait_peak": metrics["num_requests_waiting_peak"],
                "prefix_hit": metrics["prefix_hit_rate"],
            })
    output.sort(key=lambda row: (row["in"], row["c"], row["rps"] or 0))
    return output


def sampled_capacity(rows, threshold):
    """Highest tested open-loop point meeting the target, never extrapolate."""
    groups = {}
    for row in rows:
        if row["rps"] is None:
            continue
        group = (row["in"], row["out"], row["c"])
        groups.setdefault(group, {}).setdefault(row["arm"], []).append(row)
    estimates = []
    for (n, output, c), arms in groups.items():
        for index, (arm, points) in enumerate(arms.items()):
            rates = [p["rps"] for p in points if p["SLO%"] >= threshold]
            best = max(rates, default=None)
            if index == 0:
                reference = best
            estimates.append({"arm": arm, "in": n, "out": output, "c": c,
                              "SLO target%": threshold, "highest tested pass rps": best,
                              "vs first×": ratio(best, reference),
                              "top point passes": best == max(p["rps"] for p in points)})
    return estimates


def task_rows(path):
    if path.suffix == ".jsonl":
        data = {"results": [json.loads(s) for s in path.read_text().splitlines() if s.strip()]}
    else:
        data = json.loads(path.read_text())
    # PR #50 also bundles concurrency probes and two offline suites. Never pool them.
    data = data.get("local24_serial", data)
    summary = data.get("summary", {})
    if "count" in summary and summary["count"] != len(data["results"]):
        raise ValueError("partial task report")
    rows = {}
    kinds = set()
    for row in data["results"]:
        key = (row["id"], row.get("repeat", 0))
        if key in rows:
            raise ValueError(f"duplicate task: {key}")
        if "total_seconds" in row:
            kind = "local-agent"
            completed, success, seconds = row["completed"], row["task_success"], row["total_seconds"]
        elif "task_success" in row:
            kind = "jiuwenswarm"
            completed, success, seconds = row["status"] == "completed", row["task_success"], row["seconds"]
        else:
            kind = "offline"
            completed, success, seconds = row["completed"], row["ok"], row["seconds"]
        kinds.add(kind)
        if (not isinstance(completed, bool) or not isinstance(success, bool)
                or success and not completed or not math.isfinite(seconds) or seconds < 0):
            raise ValueError(f"invalid task: {key}")
        rows[key] = (row.get("difficulty", "unspecified"), completed, success, seconds, row.get("task"))
    if len(kinds) != 1:
        raise ValueError("expected a nonempty report with one task schema")
    meta = {k: summary.get(k) for k in ("model", "agent", "concurrency", "retry_rule",
                                        "max_model_rounds", "temperature", "max_tokens")}
    return (kinds.pop(), meta), rows


def regression_bound(n, losses):
    """Conservative one-sided 95% lower bound in pp on paired success change.

    Delta = P(gain) - P(loss) >= -P(loss). Invert the binomial lower tail
    for an exact upper confidence bound on P(loss), ignoring possible gains.
    """
    if losses == n:
        return -100.0
    if losses == 0:
        return 100 * (0.05 ** (1 / n) - 1)
    lo, hi = 0.0, 1.0
    log_comb = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                for k in range(losses + 1)]
    for _ in range(48):
        p = (lo + hi) / 2
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(v + k * a + (n - k) * b) for k, v in enumerate(log_comb))
        if cdf < 0.05:
            hi = p
        else:
            lo = p
    return -100 * hi


def compare_tasks(files):
    metadata, base = task_rows(files[0])
    output = []
    for path in files:
        meta, candidate = task_rows(path)
        if metadata != meta or base.keys() != candidate.keys():
            raise ValueError("task schema, settings or task ID/repeat sets differ")
        if any(base[k][0] != candidate[k][0] or base[k][4] != candidate[k][4] for k in base):
            raise ValueError("task types or difficulty labels differ")
        for label in [None, *sorted({v[0] for v in base.values()})]:
            keys = [k for k in base if label is None or base[k][0] == label]
            n = len(keys)
            losses = sum(base[k][2] and not candidate[k][2] for k in keys)
            gains = sum(candidate[k][2] and not base[k][2] for k in keys)
            times = [candidate[k][3] for k in keys]
            common = [k for k in keys if base[k][2] and candidate[k][2]]
            relative = ratio(sum(times), sum(base[k][3] for k in keys))
            independent_ids = len({k[0] for k in keys}) == n
            output.append({
                "report": path.stem, "type": meta[0], "difficulty": label or "ALL", "n": n,
                "completed": sum(candidate[k][1] for k in keys),
                "success": sum(candidate[k][2] for k in keys),
                "success%": 100 * sum(candidate[k][2] for k in keys) / n,
                "lost": losses, "gained": gains, "Δpp": 100 * (gains - losses) / n,
                "lower95pp": regression_bound(n, losses) if independent_ids and path != files[0] else None,
                "mean_s": statistics.fmean(times), "p95_s": percentile(times, 0.95),
                "saved%": 100 * (1 - relative) if relative is not None else None,
                "both_ok": len(common),
                "both_ok_time×": ratio(sum(candidate[k][3] for k in common), sum(base[k][3] for k in common)),
            })
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("engine", "tasks"))
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--output", type=Path, help="report stem for .md and .json")
    p.add_argument("--target", type=float, default=90, help="required joint SLO percentage")
    args = p.parse_args()
    if not 0 < args.target <= 100:
        p.error("target must be in (0, 100]")
    capacity = []
    try:
        if args.kind == "engine":
            reports = [json.loads(path.read_text()) for path in args.files]
            meta = [r["meta"] for r in reports]
            if len(set(m["tag"] for m in meta)) != len(meta):
                raise ValueError("choose distinct run tags")
            rows = compare_engine(reports)
            capacity = sampled_capacity(rows, args.target)
            note = ("首份为分母。策略为请求值，实际路径需查 trace。KVpeak 和 prefix_hit 为比例。"
                    "失败仍计入 SLO 分母，失败组不算吞吐加速比。单轮仅作筛选。")
        else:
            if len({path.stem for path in args.files}) != len(args.files):
                raise ValueError("choose distinct report names")
            meta = [path.name for path in args.files]
            rows = compare_tasks(args.files)
            note = ("首份为分母。saved% 计入全部任务，正值表示节省。lower95pp 是独立任务假设下的保守下界，"
                    "重复 ID 不计算。offline 只作回归。#50 合集仅读 local24_serial。")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    md = f"# MixKV {args.kind}\n\n{note}\n\n{table(rows)}\n"
    if capacity:
        md += "\n## 到达率筛选\n\n仅列已测达标点，最高档通过时仍需向上探测。有限请求不能证明可持续容量。\n\n"
        md += table(capacity) + "\n"
    if args.output:
        if any(args.output.with_suffix(ext).resolve() == f.resolve()
               for ext in (".json", ".md") for f in args.files):
            p.error("choose an output stem distinct from your input files")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_suffix(".md").write_text(md, encoding="utf-8")
        args.output.with_suffix(".json").write_text(
            json.dumps({"inputs": meta, "rows": rows, "capacity": capacity}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
