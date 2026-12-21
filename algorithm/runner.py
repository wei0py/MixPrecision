"""Single-host vLLM experiment supervisor. The Python parent never initializes NPU/CUDA."""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from evaluate import POLICY_BITS, REQUESTED_CACHE, infer, load_items, route, summarize


def groups(raw, tp, ascend):
    if raw is None or raw == "":
        return []  # Never invent devices when the scheduler does not expose a list.
    ids = [v.strip() for v in raw.split(",")]
    pattern = r"0|[1-9][0-9]*" if ascend else r"0|[1-9][0-9]*|(?:GPU|MIG)-[\w./-]+"
    if any(not re.fullmatch(pattern, v) for v in ids) or len(set(ids)) != len(ids):
        raise ValueError("设备列表有重复、空项或无效编号")
    if len(ids) < tp:
        raise ValueError(f"可见设备不足 TP={tp}")
    return [",".join(ids[i:i + tp]) for i in (0, tp) if i + tp <= len(ids)]


# Require explicit runtime evidence. CLI options, startup config dumps and
# advertised capabilities cannot establish which KV implementation ran.
def evidence(path, stage):
    target = REQUESTED_CACHE[stage]
    actual, backends, lines = set(), set(), []
    conflict = False
    with path.open(errors="replace") as log:
        for num, raw in enumerate(log, 1):
            line = re.sub(r"\x1b\[[0-9;]*m", "", raw).lower()
            if re.search(r"\bkv[ _-]?cache|kv[ _-]?quant|int[48]_per_token_head", line) and re.search(
                    r"fall(?:ing)?[ _-]?back|unsupported|not supported|disabled|ignored|revert(?:ing)? to", line):
                conflict = True
                lines.append(num)
            if re.search(r"--kv-cache|non-default args|namespace\(|engine config|requested|supported types", line):
                continue
            dtype = re.search(r"\b(?:actual|effective|active)[ _-]kv[ _-]cache[ _-]dtype\s*[:=]\s*([\w.]+)", line)
            backend = re.search(r"\b(?:actual|effective|active)[ _-]attention[ _-]backend\s*[:=]\s*([\w.]+)", line)
            if not backend:
                backend = re.search(r"\busing ([\w.]+) attention backend\b", line)
            if dtype or backend:
                lines.append(num)
            if dtype:
                actual.add(dtype[1].removeprefix("torch.").replace("bfloat16", "bf16"))
            if backend:
                backends.add(backend[1])
    expected = "bf16" if stage == "baseline" else target
    known = actual - {"auto", "unknown", "none"}
    state = "unverified"
    if conflict or known - {expected}:
        state = "mismatch"
    elif actual == {expected} and len(backends) == 1 and backends.isdisjoint({"auto", "unknown", "none"}):
        state = "verified"
    return dict(requested_kv_dtype=target, actual_kv_dtype=sorted(actual) or None,
                attention_backend=sorted(backends) or None, verification_status=state,
                log=str(path), evidence_lines=lines[:30])


def stop(proc, grace=25):
    for sig, limit in [(signal.SIGTERM, grace), (signal.SIGKILL, 5)]:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            proc.poll()
            return
        end = time.monotonic() + limit
        while time.monotonic() < end:
            try:
                proc.wait(timeout=.1)
            except subprocess.TimeoutExpired:
                continue
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.1)
    raise RuntimeError("进程组仍存在，停止加载后续模型")


def read_startup_tail(log):
    try:
        with log.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            offset = max(0, size - 8192)
            stream.seek(offset)
            lines = stream.read(8192).decode("utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if offset:
        lines = lines[1:]
    return "\n".join(lines[-60:])


def registry_aborted(log):
    registry_error = native_abort = False
    try:
        with log.open(encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                line = raw.lower()
                registry_error |= (
                    "error in inspecting model architecture" in line or
                    "failed to be inspected" in line or
                    ("vllm.model_executor.models.registry" in line and "died with" in line)
                )
                native_abort |= ("sigabrt" in line or "fatal python error: aborted" in line or
                                 "corrupted size vs. prev_size" in line)
                if registry_error and native_abort:
                    return True
    except OSError:
        return False
    return False


def launch(stage, group, log, env, children):
    bits = POLICY_BITS[stage]
    port = 8000 + bits
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    child = dict(env, HF_HUB_OFFLINE="1")
    ascend = env["MIXKV_BACKEND"] == "ascend"
    child.setdefault("PYTHONFAULTHANDLER", "1")
    if group:
        child["ASCEND_RT_VISIBLE_DEVICES" if ascend else "CUDA_VISIBLE_DEVICES"] = group
    cmd = ["vllm", "serve", env["MODEL"], "--served-model-name", "qwen",
           "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
           "--kv-cache-dtype", REQUESTED_CACHE[stage], "--tensor-parallel-size", env["MIXKV_TP"],
           "--max-model-len", env.get("MIXKV_MAX_LEN", "4096"), "--max-num-seqs", "4",
           "--gpu-memory-utilization", env.get("MIXKV_MEMORY", "0.85"),
           "--enforce-eager", "--no-enable-prefix-caching"]
    if bits != 16 and not ascend:
        cmd += ["--attention-backend", "TRITON_ATTN"]
    if env.get("MIXKV_DISABLE_THINKING") == "1":
        cmd += ["--language-model-only"]
    print(f"启动 {stage} 设备组 {group or '继承平台'} 日志 {log}", flush=True)
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, env=child, start_new_session=True,
                                stdout=stream, stderr=subprocess.STDOUT)
        children[stage] = proc
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        returncode = proc.poll()
        if returncode is not None:
            reason = str(returncode)
            if returncode < 0:
                try:
                    reason += f" ({signal.Signals(-returncode).name})"
                except ValueError:
                    pass
            raise RuntimeError(f"服务退出 {reason}，请检查 {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                if proc.poll() is None:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("服务启动超过 900 秒")


def measure(stage, items, folder, report, minimum):
    fixed = POLICY_BITS.get(stage)
    for bits in ([fixed] if fixed else [4, 8]):
        infer(items[0], bits)
    results = []
    with (folder / f"{stage}.jsonl").open("w") as stream:
        for item in items:
            row = infer(item, fixed or route(item))
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            results.append(row)
    stats = summarize(results)
    report["policies"][stage] = stats
    if stats["empty_answers"] or stats["invalid_stops"] or stats["exact_match"] < minimum:
        return "invalid_output"
    if not fixed and set(stats["requests_by_bits"]) != {"4", "8"}:
        return "insufficient_coverage"
    return "completed"


def save(out, report):
    data = json.dumps(report, ensure_ascii=False, indent=2)
    tmp = out / "report.json.tmp"
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(out / "report.json")
    lines = ["# 双池实验", "", f"状态 **{report['status']}** · 验收 {report['accepted']}",
             "", f"日志 `{report['log_dir']}`", "",
             "|阶段|执行|精度证据|匹配|空答|截断|P50 / P95 秒|", "|---|---|---|---|---|---|---|"]
    for stage, status in report["stages"].items():
        check = report["verification"].get(stage, {}).get("verification_status", "见两池" if stage == "route" else "—")
        s = report["policies"].get(stage)
        metrics = (f"{s['correct']}/{s['samples']}|{s['empty_answers']}|{s['length_stops']}|"
                   f"{s['median_seconds']} / {s['p95_seconds']}" if s else "—|—|—|—")
        lines.append(f"|{stage}|{status}|{check}|{metrics}|")
    lines += ["", "bits 表示目标池。实际类型、证据行和设备分组见 report.json。串行延迟仅用于联调。"]
    lines += [f"- {k} {v}" for k, v in report["errors"].items()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(env):
    mode = env["MODE"]
    tp = int(env["MIXKV_TP"])
    backend = env["MIXKV_BACKEND"]
    probe = env.get("MIXKV_PROBE") == "1"
    minimum = float(env.get("MIXKV_MIN_EM", "0"))
    if tp < 1 or mode not in {"experiment", "dual", *POLICY_BITS}:
        raise ValueError("无效 TP 或模式")
    out = Path(env["OUT"])
    logs = Path(env.get("LOG_DIR") or out)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "experiment":
        out = Path(tempfile.mkdtemp(prefix="experiment.", dir=out))
        logs = logs / out.name
    logs.mkdir(parents=True, exist_ok=True)
    print(f"结果 {out} 日志 {logs}", flush=True)
    stages = {}
    checks = {}
    errors = {}
    report = dict(mode=mode, backend=backend, tensor_parallel_size=tp, probe_only=probe,
                  model=Path(env["MODEL"]).name, dataset=Path(env["DATA"]).name,
                  max_model_len=int(env.get("MIXKV_MAX_LEN", "4096")), log_dir=str(logs),
                  min_exact_match=minimum, policies={}, verification=checks, errors=errors,
                  stages=stages, startup_diagnostics={}, status="running", accepted=False)
    if env.get("MIXKV_RUNTIME_OVERLAY"):
        report["runtime_overlay"] = json.loads(env["MIXKV_RUNTIME_OVERLAY"])
    children = {}

    def cleanup():
        for stage, proc in list(children.items()):
            try:
                stop(proc)
                del children[stage]
            except Exception as exc:
                errors["cleanup_" + stage] = str(exc)
        if children:
            raise RuntimeError("进程清理失败")

    def batch(pools, dual=False):
        ready = []
        for stage, group in pools:
            path = logs / f"kv{POLICY_BITS[stage]}.log"
            try:
                launch(stage, group, path, env, children)
                ready.append((stage, path))
            except Exception as exc:
                stages[stage] = "startup_failed"
                errors[stage] = str(exc)
                tail = read_startup_tail(path)
                report["startup_diagnostics"][stage] = {
                    "failure_kind": "model_registry_abort" if registry_aborted(path) else None,
                    "log": str(path),
                    "returncode": children[stage].returncode if stage in children else None,
                    "tail": tail,
                }
                print(f"{stage} 启动失败，{exc}", flush=True)
                if tail:
                    print(f"{stage} 服务日志末尾\n{tail}", flush=True)
                save(out, report)
                if stage in children:
                    stop(children[stage])
                    del children[stage]

        def evaluate(stage):
            folder = out / stage if mode == "experiment" else out
            try:
                folder.mkdir(exist_ok=True)
                stages[stage] = measure(stage, items, folder, report, minimum)
            except Exception as exc:
                stages[stage] = "evaluation_failed"
                errors[stage] = f"{type(exc).__name__} {exc}"
            print(stage, stages[stage], errors.get(stage, ""), flush=True)

        for stage, path in ready:
            evaluate(stage)
            checks[stage] = evidence(path, stage)
            save(out, report)
        if dual:
            if all(stages[s] == "completed" and
                   checks[s]["verification_status"] in ({"verified", "unverified"} if probe else {"verified"})
                   for s in ("4", "8")):
                evaluate("route")
            else:
                stages["route"] = "skipped_kv_probe"
        cleanup()
        for stage, path in ready:
            checks[stage] = evidence(path, stage)
        save(out, report)

    try:
        ascend = backend == "ascend"
        raw = env.get("ASCEND_RT_VISIBLE_DEVICES" if ascend else "CUDA_VISIBLE_DEVICES")
        if raw == "":
            raise ValueError("平台设备列表为空，请核对挂载")
        if raw is None and not ascend and mode in ("dual", "experiment"):
            # Query in a separate process to avoid retaining a CUDA context.
            count = int(subprocess.check_output([sys.executable, "-c",
                        "import torch; print(torch.cuda.device_count())"], timeout=30))
            raw = ",".join(map(str, range(count)))
        layout = groups(raw, tp, ascend)
        report["device_groups"] = layout
        first = layout[0] if layout else None
        if mode == "dual" and len(layout) < 2:
            raise ValueError(f"双池需要同容器 {2*tp} 个互异可见设备及可切分列表")
        items = load_items(env["DATA"])
        if mode in POLICY_BITS:
            batch([(mode, first)])
        else:
            if mode == "experiment":
                batch([("baseline", first)])
            baseline_failure = report["startup_diagnostics"].get("baseline", {})
            if baseline_failure.get("failure_kind") == "model_registry_abort":
                stages.update({stage: "skipped_model_registry_abort" for stage in ("4", "8", "route")})
                print("BF16 基线在模型架构检查时崩溃，跳过使用同一模型的 KV4、KV8 和混合路由。", flush=True)
            elif len(layout) == 2:
                batch([("4", first), ("8", layout[1])], dual=True)
            else:
                for stage in ("4", "8"):
                    batch([(stage, first)])
                stages["route"] = "skipped_device_layout"
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        errors["run"] = f"{type(exc).__name__} {exc}"
    finally:
        try:
            cleanup()
        except Exception as exc:
            errors["cleanup"] = str(exc)
    ok = bool(stages) and not errors and all(
        status == "completed" or (probe and status == "skipped_device_layout")
        for status in stages.values())
    verified = bool(checks) and all(c["verification_status"] == "verified" for c in checks.values())
    if any(c["verification_status"] == "mismatch" for c in checks.values()):
        ok = False
    report["accepted"] = not probe and ok and verified and all(s == "completed" for s in stages.values())
    report["status"] = ("completed" if report["accepted"] else "probe_only" if ok and probe
                        else "unverified" if ok else "partial" if "completed" in stages.values() else "failed")
    save(out, report)
    print(report["status"], errors, out / "report.json", flush=True)
    return 0 if report["accepted"] or (probe and ok) else 1


if __name__ == "__main__":
    def terminate(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit("任务收到终止信号")
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(run(os.environ))
