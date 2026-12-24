"""Probe the installed serving stack on a local model, one KV format at a time."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evaluate import RESPONSE_ERRORS, discover_model, request_json, write_json

DEFAULT_KV_DTYPES = ("auto", "int8_per_token_head", "fp8_e4m3", "int4_per_token_head")
BF16_KV_ALIAS = "bfloat16"
INT8_WRITE = "Ascend INT8 KV write"
INT8_DECODE = "Ascend INT8 KV read"
CACHE_CONFIG = re.compile(r"Using\s+([\w.]+)\s+data type to store kv cache")
CLI_KV_CHOICES = re.compile(r"--kv-cache-dtype\s+\{([\w,\s]+)\}")
ERROR_CODES = re.compile(r"\b(?:161002|EZ\d{4})\b")
STARTUP_HINT = re.compile(r"ValueError|TypeError|RuntimeError|Exception|Error:|EZ\d{4}|161002")


def kv_cache_dtypes(value):
    names = tuple(part.strip() for part in value.split(","))
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names):
        raise argparse.ArgumentTypeError("KV dtype 必须是逗号分隔的 vLLM dtype 名称，且不能重复")
    return names


def context_lengths(value):
    try:
        lengths = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("上下文长度必须是逗号分隔的整数") from error
    if min(lengths) < 1 or len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("上下文长度必须为正整数且不能重复")
    return lengths


def json_object(value):
    try:
        result = json.loads(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("speculative config 必须是 JSON 对象") from error
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("speculative config 必须是 JSON 对象")
    return result


def runtime_python(command, explicit):
    if explicit is not None:
        return [str(explicit.absolute()), "-E"]
    if len(command) == 3:
        return command[:2]
    executable = shutil.which(command[0])
    if executable:
        try:
            with Path(executable).open("rb") as stream:
                shebang = stream.readline(512).decode("utf-8", errors="replace").strip()
            interpreter = Path(shebang[2:])
            if (shebang.startswith("#!") and interpreter.is_absolute() and interpreter.name.startswith("python")
                    and interpreter.is_file()):
                return [str(interpreter), "-E"]
        except OSError:
            pass
    return None


def write_runtime_inventory(path, backend):
    report = {"python": sys.executable, "python_version": sys.version.split()[0],
              "packages": {}, "errors": {}}
    for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton-ascend"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None

    if backend == "ascend":
        cann = os.environ.get("ASCEND_HOME_PATH")
        if cann:
            for name in ("version.info", "ascend_toolkit_install.info", "aarch64-linux/ascend_toolkit_install.info"):
                source = Path(cann) / name
                if source.is_file():
                    report["cann_version_file"] = str(source)
                    report["cann_version_info"] = source.read_text(encoding="utf-8", errors="replace")[:4000]
                    break
        try:
            import torch
            import torch_npu  # noqa: F401

            report["visible_npu_names"] = [
                torch.npu.get_device_name(index) for index in range(torch.npu.device_count())
            ]
            if report["visible_npu_names"]:
                sample = torch.ones((16, 16), device="npu", dtype=torch.bfloat16)
                report["npu_bf16_smoke"] = float((sample @ sample)[0, 0])
                if hasattr(torch.npu, "get_soc_version"):
                    report["npu_soc_version"] = torch.npu.get_soc_version()
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as error:
            report["errors"]["npu"] = f"{type(error).__name__}: {error}"
    try:
        import vllm
        from vllm.platforms import current_platform

        report["vllm_file"] = vllm.__file__
        report["vllm_device_type"] = current_platform.device_type
        report["vllm_platform"] = type(current_platform).__module__
        if backend == "ascend":
            import vllm_ascend

            report["vllm_ascend_file"] = vllm_ascend.__file__
            from vllm_ascend import _build_info

            report["ascend_build"] = {"soc": getattr(_build_info, "__soc_version__", None),
                                      "device_type": getattr(_build_info, "__device_type__", None)}
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as error:
        report["errors"]["vllm"] = f"{type(error).__name__}: {error}"
    write_json(path, report)


def capture(command, path, env, timeout=60):
    with path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(error, file=log)
            return {"status": "failed", "log": path.name, "error": str(error)}
    return {"status": "passed" if result.returncode == 0 else "failed",
            "log": path.name, "returncode": result.returncode}


def collect_runtime(args, command, backend, logs, env):
    help_file = logs / "vllm-serve-help.log"
    checks = {
        "cli_version": capture([*command, "--version"], logs / "vllm-version.log", env),
        "serve_help": capture([*command, "serve", "--help=all"], help_file, env),
    }
    if checks["serve_help"]["status"] != "passed":
        checks["serve_help"] = capture([*command, "serve", "--help"], help_file, env)
    if backend == "ascend":
        checks["npu_smi"] = capture(["npu-smi", "info"], logs / "npu-smi.log", env, timeout=30)
    python = runtime_python(command, args.vllm_python)
    if python:
        runtime_path = logs / "runtime.json"
        checks["selected_python"] = capture(
            [*python, str(Path(__file__).resolve()), str(runtime_path), backend],
            logs / "runtime.log", env, timeout=90,
        )
        if runtime_path.is_file():
            checks["selected_python"]["inventory"] = json.loads(runtime_path.read_text(encoding="utf-8"))
    else:
        checks["selected_python"] = {"status": "unknown", "hint": "为启动器提供 --vllm-python"}
    help_text = help_file.read_text(encoding="utf-8", errors="replace")
    choices = CLI_KV_CHOICES.search(help_text)
    checks["serve_help"]["declared_kv_dtypes"] = (
        [name.strip() for name in choices[1].split(",")] if choices else None
    )
    return checks, help_text


def serve_kv_dtype(dtype):
    return "auto" if dtype == BF16_KV_ALIAS else dtype


def last_startup_hint(log_path):
    try:
        lines = [line.strip() for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    except OSError:
        return None
    matches = [line for line in lines if STARTUP_HINT.search(line)]
    return matches[-1] if matches else (lines[-1] if lines else None)


def serving_command(args, command, model, dtype, port, help_text, config):
    options = [
        "serve", str(model), "--served-model-name", "qwen", "--host", "127.0.0.1", "--port", str(port),
        "--dtype", args.model_dtype, "--kv-cache-dtype", serve_kv_dtype(dtype),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--max-model-len", str(args.max_model_len), "--max-num-seqs", "1",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    if getattr(args, "probe_pin_block_size", False):
        options.extend(["--block-size", str(args.probe_block_size)])
    if args.probe_serving != "graph":
        options.append("--enforce-eager")
    options.append("--enable-prefix-caching" if args.probe_serving == "prefix" else "--no-enable-prefix-caching")
    if args.probe_serving == "prefix" and "--enable-prompt-tokens-details" in help_text:
        options.append("--enable-prompt-tokens-details")
    if config.get("model_type", "").startswith("qwen3_5") and "--language-model-only" in help_text:
        options.append("--language-model-only")
    if args.quantization:
        options.extend(["--quantization", args.quantization])
    if args.speculative_config is not None:
        options.extend(["--speculative-config", json.dumps(args.speculative_config)])
    return [*command, *options]


def stop_engine(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def wait_for_model(process, api_base, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError(f"vLLM 在就绪前退出，退出码 {process.returncode}")
        try:
            model = discover_model(api_base)
        except RESPONSE_ERRORS:
            time.sleep(0.5)
        else:
            if process.poll() is None:
                return model
    raise TimeoutError(f"/v1/models 在 {timeout} 秒内未就绪")


def decode(api_base, model, prompt, output_tokens, timeout, expected_prompt_tokens=None):
    start = time.monotonic()
    response = request_json(
        f"{api_base}/completions",
        payload={"model": model, "prompt": prompt, "temperature": 0, "seed": 0,
                 "ignore_eos": True, "min_tokens": output_tokens, "max_tokens": output_tokens,
                 "add_special_tokens": False},
        timeout=timeout,
    )
    usage = response["usage"]
    choice = response["choices"][0]
    if usage["completion_tokens"] != output_tokens or choice.get("finish_reason") == "error":
        raise ValueError(f"预期生成 {output_tokens} tokens，实际 {usage['completion_tokens']}")
    if expected_prompt_tokens is not None and usage["prompt_tokens"] != expected_prompt_tokens:
        raise ValueError(f"预期输入 {expected_prompt_tokens} tokens，实际 {usage['prompt_tokens']}")
    return {"status": "passed", "seconds": round(time.monotonic() - start, 4),
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "finish_reason": choice.get("finish_reason"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}


def prefix_input(api_base, model, target, timeout):
    response = request_json(
        f"{api_base.removesuffix('/v1')}/tokenize",
        payload={"model": model, "prompt": " 常规巡检记录，无新增告警。" * target, "add_special_tokens": False},
        timeout=timeout,
    )
    tokens = response["tokens"][:target]
    if len(tokens) != target:
        raise ValueError(f"分词器仅返回 {len(tokens)} 个 token，目标为 {target}")
    return tokens


def probe_requests(args, api_base, model, row):
    phases = [("short", None), ("cross_block", args.probe_block_size + 3)]
    phases.extend((f"context_{length}", length) for length in args.probe_contexts)
    if args.probe_serving == "prefix":
        phases.append(("prefix_repeat", args.probe_contexts[-1] if args.probe_contexts else args.probe_block_size + 3))

    for name, length in phases:
        try:
            prompt = "Complete the sequence: one, two, three," if length is None else prefix_input(
                api_base, model, length, args.probe_timeout
            )
            row["probes"][name] = decode(api_base, model, prompt, args.probe_output_tokens,
                                         args.probe_timeout, length)
        except RESPONSE_ERRORS as error:
            row["probes"][name] = {"status": "failed", "error": str(error)}
            row["status"] = f"{name}_failed"
            return
    row["status"] = "decoded"


def evidence(log_path):
    configured, codes, writes, reads = set(), set(), [], []
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            configured.update(CACHE_CONFIG.findall(line))
            codes.update(ERROR_CODES.findall(line))
            if INT8_WRITE in line and "K/V=torch.int8/torch.int8" in line and len(writes) < 2:
                writes.append(line.strip())
            if (INT8_DECODE in line and "state=DecodeOnly" in line
                    and "K/V=torch.int8/torch.int8" in line and len(reads) < 2):
                reads.append(line.strip())
    return {"configured_kv_dtypes": sorted(configured), "runtime_kv_dtype": "int8" if writes and reads else None,
            "runtime_evidence": writes + reads, "error_codes": sorted(codes)}


def probe_stage(args, command, model, config, dtype, log_path, help_text, env):
    serve_dtype = serve_kv_dtype(dtype)
    row = {"requested_kv_dtype": dtype, "serve_kv_dtype": serve_dtype, "log": log_path.name, "probes": {}}
    if serve_dtype != dtype:
        print(f"KV {dtype}: 不是 BF16 基线参数，改为 --kv-cache-dtype {serve_dtype}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = None
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            api_base = f"http://127.0.0.1:{port}/v1"
            serve = serving_command(args, command, model, serve_dtype, port, help_text, config)
            row["serve_command"] = serve
            start = time.monotonic()
            process = subprocess.Popen(serve, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            model_id = wait_for_model(process, api_base, args.startup_timeout)
        except (ValueError, OSError) as error:
            row["status"] = "startup_timeout" if isinstance(error, TimeoutError) else "startup_failed"
            row["startup_error"] = str(error)
        else:
            row["startup_seconds"] = round(time.monotonic() - start, 3)
            probe_requests(args, api_base, model_id, row)
        finally:
            if process is not None:
                stop_engine(process)
    if row.get("status") in {"startup_failed", "startup_timeout"}:
        hint = last_startup_hint(log_path)
        if hint:
            row["startup_log_hint"] = hint
    proof = evidence(log_path)
    row.update(proof)
    if row["status"] == "decoded":
        if proof["runtime_kv_dtype"] is None:
            row["status"] = "decoded_unverified"
        elif serve_dtype not in {"auto", "int8_per_token_head"}:
            row["status"] = "kv_dtype_mismatch"
    return row


def save_report(out, report):
    write_json(out / "report.json", report)
    target = f"模型 `{report['model']}`，TP={report['tensor_parallel_size']}。" if report["model"] else "运行时预检。"
    lines = ["# vLLM 能力探测", "", target, f"状态 `{report['status']}`。",
             f"原始日志位于 `{report['log_dir']}`。", "",
             "| 请求 KV dtype | 阶段状态 | 引擎配置日志 | 实际写读 dtype | 短 / 跨块 | 错误码 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in report["stages"]:
        probes = row["probes"]
        short, cross = (probes.get(name, {}).get("status", "—") for name in ("short", "cross_block"))
        lines.append(f"| {row['requested_kv_dtype']} | {row['status']} | "
                     f"{', '.join(row['configured_kv_dtypes']) or '—'} | {row['runtime_kv_dtype'] or '—'} | "
                     f"{short} / {cross} | {', '.join(row['error_codes']) or '—'} |")
    hints = [row for row in report["stages"] if row.get("startup_log_hint")]
    if hints:
        lines.extend(["", "启动失败摘录："])
        lines.extend(f"- `{row['requested_kv_dtype']}`：{row['startup_log_hint']}" for row in hints)
    lines.extend(["", "`decoded_unverified` 表示连续解码已通过，实际 KV dtype 仍需后端 trace。",
                  "长上下文和 prefix 复用探测见 `report.json` 的 `probes` 字段。"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args, command, model, config, backend, output_dir, log_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="capability.", dir=output_dir))
    logs = log_dir / out.name
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.probe_model_runner != "auto":
        env["VLLM_USE_V2_MODEL_RUNNER"] = str(int(args.probe_model_runner == "2"))
    env.setdefault("VLLM_ASCEND_ENABLE_AGENT_HINT", "0")

    report = {
        "model": str(model) if model is not None else None, "model_type": config.get("model_type"),
        "config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest() if model else None,
        "checkpoint_quantization": config.get("quantization_config"), "requested_quantization": args.quantization,
        "model_dtype": args.model_dtype, "backend": backend, "tensor_parallel_size": args.tensor_parallel_size,
        "max_model_len": args.max_model_len, "block_size_requested": args.probe_block_size,
        "block_size_pinned": bool(getattr(args, "probe_pin_block_size", False)),
        "serving_profile": args.probe_serving, "speculative_config": args.speculative_config,
        "model_runner_env": env.get("VLLM_USE_V2_MODEL_RUNNER"), "log_dir": str(logs),
        "runtime_env": {name: env.get(name) for name in (
            "ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_HOME_PATH", "VLLM_ASCEND_ENABLE_AGENT_HINT"
        )},
        "status": "running", "stages": [],
    }
    print(f"能力探测结果 {out}\n服务日志 {logs}", flush=True)
    report["runtime_checks"], help_text = collect_runtime(args, command, backend, logs, env)
    if model is None:
        ready = all(report["runtime_checks"][name]["status"] == "passed" for name in ("cli_version", "serve_help"))
        report["status"] = "inventory_only" if ready else "inventory_cli_failed"
        save_report(out, report)
        return 0 if ready else 1
    save_report(out, report)
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for dtype in args.kv_cache_dtypes:
            row = probe_stage(args, command, model, config, dtype, logs / f"serve-{dtype}.log", help_text, env)
            report["stages"].append(row)
            save_report(out, report)
            print(f"KV {dtype}: {row['status']}", flush=True)
    except (SystemExit, KeyboardInterrupt):
        report["status"] = "interrupted"
        save_report(out, report)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    decoded = sum(row["status"] in {"decoded", "decoded_unverified"} for row in report["stages"])
    report["status"] = "completed" if decoded == len(report["stages"]) else ("partial" if decoded else "failed")
    save_report(out, report)
    return 0 if decoded else 1


if __name__ == "__main__":
    write_runtime_inventory(Path(sys.argv[1]), sys.argv[2])
