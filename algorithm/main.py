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

from evaluate import load_items

TARGET_DTYPES = {"int4_per_token_head", "int8_per_token_head"}
QWEN_MODEL = "Qwen3.5-35B-A3B"
PLATFORM_ARGUMENT = re.compile(
    r"(?:--)?(ASCEND_PROCESS_LOG|OUTPUT_DIR|LOG_DIR|sys[-_][a-zA-Z0-9_-]+)(?:=(.*))?",
    re.DOTALL,
)


def parse_task_args(parser):
    args, extra = parser.parse_known_args()
    asset_names = {args.model_asset_arg, args.dataset_asset_arg}
    assets = {}
    unknown = []
    platform_env = {}
    index = 0
    while index < len(extra):
        token = extra[index]
        index += 1
        asset_name, equals, asset_value = token.removeprefix("--").partition("=")
        match = PLATFORM_ARGUMENT.fullmatch(token)
        if match is None and asset_name not in asset_names:
            unknown.append(token)
            continue

        name, value = match.groups() if match else (asset_name, asset_value if equals else None)
        if value is None and index < len(extra):
            candidate = extra[index]
            next_name = candidate.removeprefix("--").split("=", 1)[0]
            if next_name not in asset_names and not PLATFORM_ARGUMENT.fullmatch(candidate) and (
                not candidate.startswith("-") or re.fullmatch(r"-\d+", candidate)
            ):
                value = candidate
                index += 1
        if name in {"ASCEND_PROCESS_LOG", "OUTPUT_DIR", "LOG_DIR"} and value is not None:
            platform_env[name] = value
        elif name in asset_names:
            assets[name] = value or os.environ.get(name)

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    os.environ.update(platform_env)
    return args, assets


def model_path(args, assets):
    if args.model_dir:
        return args.model_dir
    mount = assets.get(args.model_asset_arg) or os.environ.get(args.model_asset_arg)
    if mount:
        root = Path(mount)
        for candidate in (root, root / "model" / QWEN_MODEL, root / QWEN_MODEL):
            if (candidate / "config.json").is_file():
                return candidate
        raise ValueError(f"在模型资产 {root} 下找不到 {QWEN_MODEL} 的 config.json")
    return Path(os.environ.get("MODEL", "/models/qwen"))


def dataset_path(args, assets):
    source = args.dataset or assets.get(args.dataset_asset_arg)
    if not source and args.dataset_asset_arg:
        source = os.environ.get(args.dataset_asset_arg)
        if not source:
            raise ValueError(f"数据资产参数没有挂载路径：{args.dataset_asset_arg}")
    if not source:
        source = os.environ.get("DATA")
    if source:
        path = Path(source)
        if path.is_dir():
            for name in ("smoke.jsonl", "dataset.zip"):
                if (path / name).is_file():
                    return path / name
            raise ValueError(f"数据目录 {path} 中找不到 smoke.jsonl 或 dataset.zip")
        return path
    script_dir = Path(__file__).resolve().parent
    for path in (script_dir / "smoke.jsonl", Path("/data/smoke.jsonl"),
                 script_dir.parent / "dataset" / "smoke.jsonl"):
        if path.is_file():
            return path
    raise ValueError("找不到评测集，请通过 --dataset 指定 JSONL 或 ZIP 文件")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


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
    parser.add_argument("--mode", choices=("check", "baseline", "4", "8", "dual", "experiment"),
                        default=os.environ.get("MODE", "dual"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model-asset-arg", default="omni_rl_data_zck",
                        help="WiseMLOps 注入的模型资产参数名")
    parser.add_argument("--dataset-asset-arg", help="WiseMLOps 注入的评测资产参数名")
    parser.add_argument("--backend", choices=("auto", "cuda", "ascend"), default="auto")
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1)
    parser.add_argument("--max-model-len", type=positive_int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--log-dir", type=Path)
    acceptance = parser.add_mutually_exclusive_group()
    acceptance.add_argument("--strict", action="store_true", help="要求完整验收（默认）")
    acceptance.add_argument("--probe-only", action="store_true", help="允许缺少精度证据或无法分组，仍检查执行和输出")
    parser.add_argument("--min-exact-match", type=float, default=0.0)
    args, assets = parse_task_args(parser)
    if not 0 <= args.min_exact_match <= 1:
        parser.error("--min-exact-match 必须在 [0,1] 内")
    output_dir = args.output_dir or os.environ.get("OUTPUT_DIR") or os.environ.get("OUT")
    if args.mode == "check":
        return check_environment(Path(output_dir) if output_dir else None)

    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1] 内")
    try:
        model = model_path(args, assets)
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        data = dataset_path(args, assets)
        samples = len(load_items(data))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    backend = args.backend
    if backend == "auto":
        backend = "ascend" if importlib.util.find_spec("vllm_ascend") else "cuda"

    run_script = str(Path(__file__).resolve().with_name("run.sh"))
    output_path = str(Path(output_dir or "/output").resolve())
    log_path = str(Path(args.log_dir or os.environ.get("LOG_DIR") or output_path).resolve())
    print(
        f"mode={args.mode} backend={backend} TP={args.tensor_parallel_size}\n"
        f"model={model.resolve()}\ndataset={data.resolve()} ({samples} 条)\n"
        f"output={output_path}\nlogs={log_path}",
        flush=True,
    )
    env = dict(os.environ, MIXKV_PROBE=str(int(args.probe_only)),
               MIXKV_MIN_EM=str(args.min_exact_match), MODE=args.mode, MODEL=str(model.resolve()),
               DATA=str(data.resolve()), OUT=output_path, OUTPUT_DIR=output_path,
               LOG_DIR=log_path, MIXKV_BACKEND=backend,
               MIXKV_TP=str(args.tensor_parallel_size), MIXKV_MAX_LEN=str(args.max_model_len),
               MIXKV_MEMORY=str(args.gpu_memory_utilization),
               MIXKV_DISABLE_THINKING=str(int(config.get("model_type", "").startswith("qwen3_5"))))
    os.execve("/bin/bash", ["bash", run_script], env)


if __name__ == "__main__":
    raise SystemExit(main())
