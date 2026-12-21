import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path


TARGET_DTYPES = {"int4_per_token_head", "int8_per_token_head"}
PLATFORM_ARGUMENT = re.compile(
    r"(?:--)?(ASCEND_PROCESS_LOG|OUTPUT_DIR|LOG_DIR|sys[-_][a-zA-Z0-9_-]+)(?:=(.*))?",
    re.DOTALL,
)


def parse_task_args(parser):
    args, extra = parser.parse_known_args()
    unknown = []
    platform_env = {}
    index = 0
    while index < len(extra):
        token = extra[index]
        index += 1
        match = PLATFORM_ARGUMENT.fullmatch(token)
        if match is None:
            unknown.append(token)
            continue

        name, value = match.groups()
        if value is None and index < len(extra):
            candidate = extra[index]
            if not PLATFORM_ARGUMENT.fullmatch(candidate) and (
                not candidate.startswith("-") or re.fullmatch(r"-\d+", candidate)
            ):
                value = candidate
                index += 1
        if name in {"ASCEND_PROCESS_LOG", "OUTPUT_DIR", "LOG_DIR"} and value is not None:
            platform_env[name] = value

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    os.environ.update(platform_env)
    return args


def check_environment(output_dir):
    report = {
        "python": sys.version.split()[0],
        "architecture": platform.machine(),
        "working_directory": str(Path.cwd()),
        "vllm_cli": shutil.which("vllm"),
        "backend": "unknown",
        "baseline_ready": False,
        "compatible": False,
    }
    for package in ("vllm", "vllm-ascend", "torch", "torch-npu"):
        try:
            report[package.replace("-", "_") + "_version"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report[package.replace("-", "_") + "_version"] = None

    errors = {}
    try:
        import torch

        report["cuda_build"] = torch.version.cuda
        report["visible_npus"] = []
        if importlib.util.find_spec("torch_npu") is not None:
            try:
                import torch_npu  # Registers torch.npu.

                report["visible_npus"] = [
                    torch.npu.get_device_name(index)
                    for index in range(torch.npu.device_count())
                ]
            except Exception as error:
                errors["npu"] = f"{type(error).__name__}: {error}"

        report["visible_gpus"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ] if report["cuda_build"] else []
        if report["visible_npus"]:
            report["backend"] = "ascend"
            try:
                import vllm_ascend

                report["baseline_ready"] = bool(report["vllm_cli"])
            except Exception as error:
                errors["vllm_ascend"] = f"{type(error).__name__}: {error}"
            report["kv4_kv8_status"] = "unverified_on_ascend"
        elif report["visible_gpus"]:
            report["backend"] = "cuda"
            report["bf16_supported"] = torch.cuda.is_bf16_supported()
            report["baseline_ready"] = bool(report["bf16_supported"] and report["vllm_cli"])
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

            dtypes = TritonAttentionBackend.supported_kv_cache_dtypes
            report["triton_kv_dtypes"] = sorted(dtypes)
            report["missing_kv_dtypes"] = sorted(TARGET_DTYPES.difference(dtypes))
            report["compatible"] = report["baseline_ready"] and not report["missing_kv_dtypes"]
    except Exception as error:
        errors["runtime"] = f"{type(error).__name__}: {error}"
    if errors:
        report["errors"] = errors

    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result, flush=True)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "env-check.json").write_text(result + "\n", encoding="utf-8")
    return 0 if report["baseline_ready"] else 1


def main():
    parser = argparse.ArgumentParser(
        description="Run the dual-pool KV precision experiment", allow_abbrev=False
    )
    parser.add_argument("--mode", choices=("check", "baseline", "4", "8", "dual"),
                        default=os.environ.get("MODE", "dual"))
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("MODEL", "/models/qwen"))
    parser.add_argument("--dataset", type=Path, default=os.environ.get("DATA", "/data/smoke.jsonl"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--log-dir", type=Path)
    args = parse_task_args(parser)
    output_dir = args.output_dir or os.environ.get("OUTPUT_DIR") or os.environ.get("OUT")
    if args.mode == "check":
        return check_environment(Path(output_dir) if output_dir else None)

    if not (args.model_dir / "config.json").is_file():
        parser.error(f"模型目录中没有 config.json：{args.model_dir}")
    if not args.dataset.is_file():
        parser.error(f"找不到 JSONL 数据文件：{args.dataset}")

    run_script = str(Path(__file__).resolve().with_name("run.sh"))
    output_path = str(Path(output_dir or "/output").resolve())
    log_path = str(Path(args.log_dir or os.environ.get("LOG_DIR") or output_path).resolve())
    env = dict(os.environ, MODE=args.mode, MODEL=str(args.model_dir.resolve()),
               DATA=str(args.dataset.resolve()), OUT=output_path, OUTPUT_DIR=output_path,
               LOG_DIR=log_path)
    os.execve("/bin/bash", ["bash", run_script], env)


if __name__ == "__main__":
    raise SystemExit(main())
