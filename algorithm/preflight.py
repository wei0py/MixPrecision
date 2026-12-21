"""Run image checks in isolated children before loading the target model."""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate import infer
from inventory import ascend_inventory, loaded_runtime_libraries, package_inventory, system_inventory
from runner import evidence, launch, read_startup_tail, stop

TARGET_DTYPES = {"int4_per_token_head", "int8_per_token_head"}
SERVE_OPTIONS = {
    "--dtype", "--enforce-eager", "--gpu-memory-utilization", "--host", "--kv-cache-dtype",
    "--max-model-len", "--max-num-seqs", "--no-enable-prefix-caching", "--port",
    "--served-model-name", "--tensor-parallel-size",
}
RESULT_PREFIX = "MIXKV_CHECK_RESULT "


def accelerator_probe(expected):
    import torch
    import vllm
    from vllm.platforms import current_platform

    device_type = current_platform.device_type
    backend = {"npu": "ascend", "cuda": "cuda"}.get(device_type)
    if not backend or (expected != "auto" and backend != expected):
        raise RuntimeError(f"预期后端 {expected}，vLLM 激活设备类型 {device_type}")
    if backend == "ascend":
        import torch_npu  # Registers torch.npu.

        runtime = torch.npu
    else:
        runtime = torch.cuda
    devices = [runtime.get_device_name(i) for i in range(runtime.device_count())]
    if not devices:
        raise RuntimeError(f"vLLM 激活了 {backend}，当前容器没有可见设备")
    print(f"vLLM 激活 {device_type}，可见设备 {devices}", flush=True)
    tensor = torch.ones(1, dtype=torch.bfloat16, device=f"{device_type}:0")
    if (tensor + tensor).item() != 2.0:
        raise RuntimeError("BF16 加法结果异常")
    result = {"backend": backend, "vllm_device_type": device_type, "visible_devices": devices,
              "visible_npus": devices if backend == "ascend" else [],
              "visible_gpus": devices if backend == "cuda" else [],
              "bf16_device_operation": True, "cuda_build": torch.version.cuda,
              "active_runtime": {
                  "vllm_version": getattr(vllm, "__version__", None),
                  "vllm_platform_class": f"{type(current_platform).__module__}.{type(current_platform).__name__}",
                  "torch_version": getattr(torch, "__version__", None),
                  "torch_git_version": getattr(torch.version, "git_version", None),
                  "torch_cxx11_abi": torch.compiled_with_cxx11_abi()
                  if hasattr(torch, "compiled_with_cxx11_abi") else None,
                  "torch_npu_version": getattr(torch_npu, "__version__", None) if backend == "ascend" else None,
                  "loaded_libraries": loaded_runtime_libraries(),
              }}
    if backend == "cuda":
        try:
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

            result["triton_kv_dtypes"] = sorted(TritonAttentionBackend.supported_kv_cache_dtypes)
        except (ImportError, AttributeError) as error:
            result["triton_probe_error"] = str(error)
    print(RESULT_PREFIX + json.dumps(result), flush=True)


def model_config_probe(model, max_len, text_only):
    from vllm.engine.arg_utils import EngineArgs

    kwargs = dict(model=model, dtype="bfloat16", max_model_len=int(max_len),
                  trust_remote_code=False)
    if text_only == "1":
        kwargs["language_model_only"] = True
    config = EngineArgs(**kwargs).create_model_config()
    print(RESULT_PREFIX + json.dumps({
        "architectures": getattr(config.hf_config, "architectures", None),
        "max_model_len": config.max_model_len,
    }), flush=True)


def returncode_text(code):
    if code >= 0:
        return str(code)
    try:
        return f"{code} ({signal.Signals(-code).name})"
    except ValueError:
        return str(code)


def command_probe(name, command, logs, env, timeout):
    path = logs / f"{name}.log"
    check = {"status": "failed", "log": str(path)}
    try:
        with path.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop(proc, grace=2)
                raise RuntimeError(f"探测超过 {timeout} 秒")
        check["returncode"] = code
        if code:
            raise RuntimeError(f"探测退出 {returncode_text(code)}")
        text = path.read_text(encoding="utf-8", errors="replace")
        check["status"] = "passed"
    except (OSError, RuntimeError) as error:
        check.update(status="failed", error=str(error), tail=read_startup_tail(path))
        text = ""
    print(f"check {name} {check['status']} {path}", flush=True)
    return check, text


def child_result(check, text):
    if check["status"] == "passed":
        for line in reversed(text.splitlines()):
            if line.startswith(RESULT_PREFIX):
                try:
                    return json.loads(line.removeprefix(RESULT_PREFIX))
                except ValueError:
                    break
        check.update(status="failed", error="探测子进程没有返回结构化结果")
    return {}


def smoke_inference(model, text_only, args, backend, logs, env, count):
    path = logs / "bf16-inference.log"
    check = {"status": "failed", "log": str(path)}
    children = {}
    serving_env = dict(env, MODEL=str(model), MIXKV_BACKEND=backend,
                       MIXKV_TP=str(args.tensor_parallel_size), MIXKV_MAX_LEN=str(args.max_model_len),
                       MIXKV_MEMORY=str(args.gpu_memory_utilization),
                       MIXKV_DISABLE_THINKING=str(int(text_only)))
    try:
        if args.tensor_parallel_size > count:
            raise ValueError(f"可见设备 {count} 个，TP={args.tensor_parallel_size} 无法启动")
        launch("baseline", None, path, serving_env, children)
        row = infer({"id": "check", "task": "check", "prompt": "Reply with exactly OK.",
                     "expected": "OK"}, 16, disable_thinking=text_only)
        check["response"] = row
        check["runtime_evidence"] = evidence(path, "baseline")
        if not row["answer"] or row["finish_reason"] != "stop":
            raise RuntimeError("单条生成没有返回完整的非空答案")
        check["status"] = "passed"
    except Exception as error:
        check.update(error=f"{type(error).__name__}: {error}", tail=read_startup_tail(path))
    finally:
        try:
            for proc in children.values():
                stop(proc)
        except RuntimeError as error:
            check.update(status="failed", cleanup_error=str(error))
    print(f"check bf16_generation {check['status']} {path}", flush=True)
    return check


def run_checks(args, model, model_error, output_dir, log_dir):
    with tempfile.TemporaryDirectory(prefix="mixkv-check.") as temp:
        log_base = Path(log_dir or output_dir or temp)
        log_base.mkdir(parents=True, exist_ok=True)
        logs = Path(tempfile.mkdtemp(prefix="check.", dir=log_base))
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONFAULTHANDLER="1")
        checks = {}
        vllm = shutil.which("vllm")
        packages, requirements = package_inventory()
        report = {"python": sys.version.split()[0], "architecture": platform.machine(),
                  "working_directory": str(Path.cwd()), "vllm_cli": vllm, "backend": "unknown",
                  "compatible": False, "checks": checks, "image_label": args.image_label,
                  "ignored_asset_args": args.ignored_asset_args,
                  "runtime_source": "dataset" if env.get("MIXKV_RUNTIME_OVERLAY") else "image",
                  "system": system_inventory(), "packages": packages,
                  "declared_stack_requirements": requirements,
                  "ascend": ascend_inventory(env),
                  "ascend_rt_visible_devices": env.get("ASCEND_RT_VISIBLE_DEVICES"),
                  "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                  "log_dir": str(logs) if output_dir or log_dir else None}
        if env.get("MIXKV_RUNTIME_OVERLAY"):
            report["runtime_overlay"] = json.loads(env["MIXKV_RUNTIME_OVERLAY"])
        for pkg in ("vllm", "vllm-ascend", "vllm-omni", "torch", "torch-npu", "transformers"):
            report[pkg.replace("-", "_") + "_version"] = packages[pkg].get("version")

        npu_smi = shutil.which("npu-smi")
        if npu_smi and args.backend != "cuda":
            checks["npu_smi"], smi_info = command_probe("npu_smi", [npu_smi, "info"], logs, env, timeout=20)
            # Leave the process table in the per-command log.
            lines = []
            for line in smi_info.splitlines():
                if re.search(r"\bprocess\b", line, re.IGNORECASE):
                    break
                if len(lines) >= 36:
                    break
                lines.append(line[:300])
            report["ascend"]["npu_smi_summary"] = "\n".join(lines)
        else:
            checks["npu_smi"] = {"status": "skipped", "reason": "npu-smi 不可用或选择了 CUDA"}

        prefix = [sys.executable, str(Path(__file__).resolve())]
        checks["accelerator"], text = command_probe(
            "accelerator", [*prefix, "accelerator", args.backend], logs, env, timeout=90)
        accelerator = child_result(checks["accelerator"], text)
        report.update(accelerator)
        if report["backend"] == "ascend":
            report["kv4_kv8_status"] = "unverified_on_ascend"

        text_only = False
        if model and not model_error:
            try:
                config = json.loads((model / "config.json").read_text(encoding="utf-8"))
                text_only = config.get("model_type", "").startswith("qwen3_5")
                report["model_config_summary"] = {
                    key: config[key] for key in ("model_type", "architectures", "transformers_version",
                                                 "dtype", "torch_dtype") if key in config
                }
            except (OSError, ValueError, AttributeError) as error:
                model_error = str(error)
        if model:
            report["model"] = str(model)

        if vllm:
            checks["cli_version"], cli_text = command_probe(
                "cli_version", [vllm, "--version"], logs, env, timeout=90)
            if checks["cli_version"]["status"] == "passed":
                checks["cli_version"]["output"] = cli_text[-1500:].strip()
            checks["serve_help"], help_text = command_probe(
                "serve_help", [vllm, "serve", "--help=all"], logs, env, timeout=90)
            if checks["serve_help"]["status"] == "passed":
                required = SERVE_OPTIONS | ({"--language-model-only"} if text_only else set())
                options = set(re.findall(r"--[a-z][a-z0-9-]*", help_text))
                missing = sorted(required - options)
                advertised = sorted(TARGET_DTYPES & set(re.findall(r"\bint[48]_per_token_head\b", help_text)))
                checks["serve_help"].update(missing_options=missing, advertised_kv_dtypes=advertised)
                if missing:
                    checks["serve_help"].update(status="failed", error="当前 CLI 缺少实验所需参数")
        else:
            checks["cli_version"] = {"status": "failed", "error": "找不到 vllm 可执行文件"}
            checks["serve_help"] = {"status": "skipped", "reason": "找不到 vllm"}

        if model_error:
            checks["model_config"] = {"status": "failed", "error": model_error}
        elif model:
            checks["model_config"], text = command_probe(
                "model_config", [*prefix, "model_config", str(model), str(args.max_model_len),
                                  str(int(text_only))], logs, env, timeout=180)
            checks["model_config"].update(child_result(checks["model_config"], text))
        else:
            checks["model_config"] = {"status": "skipped", "reason": "未挂载模型"}

        report["environment_ready"] = all(checks[key]["status"] == "passed"
                                          for key in ("accelerator", "cli_version", "serve_help"))
        report["baseline_ready"] = (report["environment_ready"]
                                    and checks["model_config"]["status"] == "passed")
        report["compatible"] = (report["environment_ready"] and report["backend"] == "cuda"
                                and TARGET_DTYPES.issubset(report.get("triton_kv_dtypes", [])))
        if args.check_inference and report["baseline_ready"]:
            checks["bf16_generation"] = smoke_inference(
                model, text_only, args, report["backend"], logs, env, len(accelerator["visible_devices"]))
        elif args.check_inference:
            checks["bf16_generation"] = {"status": "skipped", "reason": "需要挂载模型并通过前置检查"}
        else:
            checks["bf16_generation"] = {"status": "skipped", "reason": "check_inference 未启用"}

        report["bf16_generation_passed"] = (
            checks["bf16_generation"]["status"] == "passed" if args.check_inference else None
        )
        ok = (report["environment_ready"] and checks["model_config"]["status"] != "failed"
              and (not args.check_inference or report["bf16_generation_passed"]))
        report["status"] = (
            "failed" if not ok else "bf16_generation_passed" if args.check_inference
            else "model_config_passed" if report["baseline_ready"] else "environment_only"
        )
        result = json.dumps(report, ensure_ascii=False, indent=2)
        print(result, flush=True)
        if output_dir:
            output = Path(output_dir)
            output.mkdir(parents=True, exist_ok=True)
            (output / "env-check.json").write_text(result + "\n", encoding="utf-8")
        return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "accelerator":
        accelerator_probe(*sys.argv[2:])
    elif sys.argv[1] == "model_config":
        model_config_probe(*sys.argv[2:])
    else:
        raise SystemExit("未知探测阶段")
