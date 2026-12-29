"""解析作业参数、定位资产并准备 vLLM 运行环境。"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate import load_items
from agent_baseline import PRECISIONS, load_baseline_items
import capability
import dev_profile

TARGET_DTYPES = {"int4_per_token_head", "int8_per_token_head"}
QWEN_MODEL = "Qwen3.5-35B-A3B"
PLATFORM_DATASET_ROOT = Path("/opt/huawei/dataset")
PLATFORM_ARGUMENT = re.compile(
    r"(?:--)?(ASCEND_PROCESS_LOG|OUTPUT_DIR|LOG_DIR|sys[-_][a-zA-Z0-9_-]+)(?:=(.*))?",
    re.DOTALL,
)
VLLM_BACKEND_PROBE = """
import sys
from vllm.platforms import current_platform

device = current_platform.device_type
backend = {"npu": "ascend", "cuda": "cuda"}.get(device)
if backend is None or sys.argv[1] not in ("auto", backend):
    raise SystemExit(f"vLLM 设备类型 {device!r} 与请求的后端 {sys.argv[1]!r} 不匹配")
print(f"mixkv_backend={backend}", flush=True)
"""


def normalize_task_args(parser, argv):
    # Only normalize the names of registered options. Asset keys and values may
    # contain underscores or hyphens with their own meaning.
    normalized = []
    for token in argv:
        key, equals, value = token.partition("=")
        option = "--" + key.removeprefix("--").replace("_", "-")
        if (key.startswith("--") or equals) and option in parser._option_string_actions:
            token = option + equals + value
        normalized.append(token)
    return normalized


def is_platform_asset(name, value):
    if not value or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", name):
        return False
    try:
        relative = Path(value).relative_to(PLATFORM_DATASET_ROOT)
    except ValueError:
        return False
    return (
        bool(relative.parts) and ".." not in relative.parts
        and relative.parts[0] in {name, f"{name}.zip"}
    )


def is_argument_boundary(token, following, asset_names):
    if PLATFORM_ARGUMENT.fullmatch(token):
        return True
    if token.startswith("-"):
        return not re.fullmatch(r"-\d+", token)
    name, equals, value = token.partition("=")
    return (
        name in asset_names or is_platform_asset(name, value if equals else following)
        or (not equals and is_platform_asset(name, os.environ.get(name)))
    )


def parse_task_args(parser, argv=None):
    # 作业平台的资产路径既可能以命令行字段注入，也可能来自环境变量。
    args, extra = parser.parse_known_args(normalize_task_args(parser, sys.argv[1:] if argv is None else argv))
    asset_names = {args.model_asset_arg, args.dataset_asset_arg, args.vllm_asset_arg} - {None}
    assets = {}
    ignored_assets = set()
    unknown = []
    platform_env = {}
    index = 0
    while index < len(extra):
        token = extra[index]
        index += 1
        name, equals, inline_value = token.removeprefix("--").partition("=")
        match = PLATFORM_ARGUMENT.fullmatch(token)
        name, value = match.groups() if match else (name, inline_value if equals else None)
        next_index = index
        if value is None and index < len(extra):
            candidate = extra[index]
            following = extra[index + 1] if index + 1 < len(extra) else None
            if not is_argument_boundary(candidate, following, asset_names):
                value = candidate
                next_index += 1
        mount = value or os.environ.get(name)
        if not match and name not in asset_names and not is_platform_asset(name, mount):
            unknown.append(token)
            continue
        index = next_index
        if name in {"ASCEND_PROCESS_LOG", "OUTPUT_DIR", "LOG_DIR"} and value is not None:
            platform_env[name] = value
        elif name in asset_names:
            assets[name] = mount
        elif not match:
            ignored_assets.add(name)

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    os.environ.update(platform_env)
    if ignored_assets:
        print(f"未使用的数据资产参数 {', '.join(sorted(ignored_assets))}", flush=True)
    return args, assets


def model_path(args, assets):
    if args.model_dir:
        return args.model_dir
    mount = assets.get(args.model_asset_arg) or os.environ.get(args.model_asset_arg)
    if args.model_subpath is not None:
        if not mount:
            raise ValueError(f"model_subpath 需要模型资产挂载路径：{args.model_asset_arg}")
        subpath = Path(args.model_subpath.lstrip("/"))
        if ".." in subpath.parts:
            raise ValueError("model_subpath 必须位于模型资产内，不能包含 ..")
        model = Path(mount) / subpath
        if not (model / "config.json").is_file():
            raise ValueError(f"模型目录中找不到 config.json：{model}")
        return model
    use_dev_profile = args.profile == dev_profile.PROFILE
    model_name = dev_profile.MODEL_NAME if use_dev_profile else QWEN_MODEL
    if mount:
        root = Path(mount)
        candidates = (root, root / "model" / model_name, root / model_name)
        if use_dev_profile:
            candidates += (root / "downloaded_models" / model_name,)
        for candidate in candidates:
            if (candidate / "config.json").is_file():
                return candidate
        raise ValueError(f"在模型资产 {root} 下找不到 {model_name} 的 config.json")
    if os.environ.get("MODEL"):
        return Path(os.environ["MODEL"])
    if use_dev_profile:
        return dev_profile.model_dir()
    return Path("/models/qwen")


def dataset_path(args, assets):
    default_name = "agent-baseline.jsonl" if args.mode == "agent-baseline" else "smoke.jsonl"
    source = args.dataset or assets.get(args.dataset_asset_arg)
    if not source and args.dataset_asset_arg:
        source = os.environ.get(args.dataset_asset_arg)
        if not source:
            raise ValueError(f"数据资产参数没有挂载路径：{args.dataset_asset_arg}")
    source = source or os.environ.get("DATA")
    if source:
        path = Path(source)
        if not path.is_dir():
            return path
        for name in dict.fromkeys((default_name, "smoke.jsonl", "dataset.zip")):
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise ValueError(f"数据目录 {path} 中找不到 {default_name}、smoke.jsonl 或 dataset.zip")
    script_dir = Path(__file__).resolve().parent
    local_data = (script_dir / default_name, script_dir.parent / "dataset" / default_name)
    mounted_data = (Path("/data") / default_name,)
    candidates = local_data + mounted_data if args.profile == dev_profile.PROFILE else mounted_data + local_data
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError("找不到评测集，请通过 --dataset 指定 JSONL 或 ZIP 文件")


def vllm_asset_path(path, asset_name, assets):
    if not asset_name or (path is not None and path.is_absolute()):
        return path
    mount = assets.get(asset_name) or os.environ.get(asset_name)
    if not mount:
        raise ValueError(f"vLLM 数据资产参数没有挂载路径：{asset_name}")
    return Path(mount) / (path or ".")


def vllm_command(path):
    if path is None:
        return ["vllm"]

    path = path.absolute()
    if path.is_dir():
        python = path / "bin" / "python"
        cli = path / "bin" / "vllm"
        if not (python.is_file() and os.access(python, os.X_OK)
                and cli.is_file() and os.access(cli, os.R_OK)):
            raise ValueError(f"vLLM 环境目录需包含可执行的 bin/python 和可读的 bin/vllm：{path}")
        # 保留虚拟环境的 Python 入口，即使它是符号链接。
        return [str(python), "-E", str(cli)]
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"vLLM 可执行文件不存在或无法执行：{path}")
    return [str(path)]


def installed_vllm_backend(python, requested_backend):
    result = subprocess.run([*python, "-c", VLLM_BACKEND_PROBE, requested_backend],
                            check=True, capture_output=True, text=True,
                            errors="replace", timeout=120)
    for line in reversed(result.stdout.splitlines()):
        if line in {"mixkv_backend=ascend", "mixkv_backend=cuda"}:
            return line.split("=", 1)[1]
    raise ValueError(f"新安装的 vLLM 未报告推理后端：{result.stdout.strip()[-1500:]}")


def install_vllm(source, offline, requested_backend):
    source = source.absolute()
    if offline:
        wheels = sorted(str(path) for path in source.glob("*.whl") if path.is_file())
        if not wheels:
            raise ValueError(f"vLLM wheel 目录中没有 .whl 文件：{source}")
        install_args = ["--no-index", "--no-deps", *wheels]
    else:
        if not source.is_file():
            raise ValueError(f"找不到 vLLM 依赖清单：{source}")
        install_args = ["--requirement", str(source)]

    environment = Path(tempfile.mkdtemp(prefix="mixkv-vllm-"))
    python = [str(environment / "bin" / "python"), "-I"]
    pip = [*python, "-m", "pip", "--disable-pip-version-check"]
    print(f"安装 vLLM 到 {environment}，来源 {source}", file=sys.stderr, flush=True)
    try:
        subprocess.run([sys.executable, "-I", "-m", "venv", str(environment)],
                       check=True, stdout=sys.stderr)
        subprocess.run([*pip, "install", "--only-binary=:all:", *install_args],
                       cwd=source if offline else source.parent, check=True, stdout=sys.stderr)
        subprocess.run([*pip, "check"], check=True, stdout=sys.stderr)
        command = vllm_command(environment)
        backend = installed_vllm_backend(python, requested_backend)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        shutil.rmtree(environment, ignore_errors=True)
        details = getattr(error, "stderr", None)
        if details:
            print(details.strip()[-4000:], file=sys.stderr, flush=True)
        reason = f"子进程退出码 {error.returncode}" if isinstance(
            error, subprocess.CalledProcessError) else str(error)
        raise ValueError(f"无法安装或初始化 vLLM：{reason}") from error
    print(f"新安装的 vLLM 后端：{backend}", file=sys.stderr, flush=True)
    return command, backend


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def write_check_report(report, output_dir):
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result, flush=True)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "env-check.json").write_text(result + "\n", encoding="utf-8")


def check_vllm_command(command, output_dir, *, runtime=None):
    checks = {}
    for name, options in (("cli_version", ["--version"]), ("serve_help", ["serve", "--help"])):
        try:
            result = subprocess.run(
                [*command, *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            checks[name] = {"status": "failed", "error": str(error)}
            continue
        checks[name] = {
            "status": "passed" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
            "output_tail": result.stdout.strip()[-2000:],
        }
    ready = all(check["status"] == "passed" for check in checks.values())
    write_check_report({
        **(runtime or {}),
        "vllm_cli": command[-1],
        "vllm_command": command,
        "cli_ready": ready,
        "baseline_ready": None,
        "checks": checks,
    }, output_dir)
    return 0 if ready else 1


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

    write_check_report(report, output_dir)
    return 0 if report["baseline_ready"] else 1


def baseline_precisions(value):
    names = [name.strip() for name in value.split(",")]
    if not set(names) <= PRECISIONS.keys() or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError(f"请从 {','.join(PRECISIONS)} 选择，以逗号分隔且不要重复")
    return names


def baseline_device_list(args, backend, logical_devices):
    parallelism = min(args.baseline_parallelism, len(args.baseline_precisions))
    if not args.npu_devices and parallelism == 1:
        return ""
    if backend == "ascend":
        known = logical_devices or dev_profile.configure_devices(os.environ)
        available = dev_profile.device_ids(known) if known else []
        selected = dev_profile.device_ids(args.npu_devices) if args.npu_devices else available
        if available and not set(selected).issubset(available):
            raise ValueError("npu_devices 必须是平台已分配的逻辑 NPU 子集")
    else:
        if args.npu_devices:
            raise ValueError("npu_devices 需要 Ascend 后端")
        mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        selected = mask.split(",") if mask else []
        if len(selected) != len(set(selected)) or any(not device for device in selected):
            raise ValueError("CUDA_VISIBLE_DEVICES 包含空编号或重复编号")
    required = parallelism * args.tensor_parallel_size
    if len(selected) < required:
        raise ValueError(
            f"并行度 {parallelism} × TP {args.tensor_parallel_size} 需要 {required} 张卡，"
            f"当前可确认 {len(selected)} 张。请检查平台设备列表或用 npu_devices 指定已分配的逻辑卡。"
        )
    return ",".join(map(str, selected))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run fixed-precision Agent baselines and KV routing experiments", allow_abbrev=False
    )
    parser.add_argument("--profile", choices=(dev_profile.PROFILE,),
                        help="使用本地 910B4 / Qwen3.5-4B 的运行参数")
    parser.add_argument("--mode", type=lambda value: value.replace("_", "-"),
                        choices=("check", "capability", "baseline", "4", "8", "dual", "experiment", "agent-baseline"),
                        default=os.environ.get("MODE"))
    parser.add_argument("--baseline-precisions", type=baseline_precisions,
                        help="Agent 基线 KV 精度，逗号分隔")
    parser.add_argument("--baseline-parallelism", type=positive_int, default=1,
                        help="每批并行运行的 Agent 基线精度数")
    parser.add_argument("--model-dtype", choices=("bfloat16", "float16"),
                        help="各实例的模型计算 dtype")
    parser.add_argument("--quantization", help="显式指定 checkpoint 对应的 vLLM 量化方法")
    parser.add_argument("--npu-devices", help="并行基线可使用的逻辑 NPU 列表，以逗号分隔")
    parser.add_argument("--baseline-repeats", type=positive_int, default=1,
                        help="每档 Agent 基线中整个评测集的重复次数")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model-asset-arg", default="omni_rl_data_zck",
                        help="作业平台注入的模型资产参数名")
    parser.add_argument("--model-subpath", help="相对于模型资产根目录的模型路径，允许前导 /")
    parser.add_argument("--dataset-asset-arg", help="作业平台注入的评测资产参数名")
    parser.add_argument("--runtime-source", choices=("image",),
                        help="使用镜像预装的 vLLM，可用 --vllm-path 指定镜像内入口")
    parser.add_argument("--vllm-path", type=Path,
                        help="vLLM 可执行文件或已安装 vLLM 的 Python 环境目录")
    parser.add_argument("--vllm-asset-arg", help="作业平台注入的 vLLM 运行环境资产参数名")
    install = parser.add_mutually_exclusive_group()
    install.add_argument("--vllm-requirements", type=Path,
                         help="用于下载并安装匹配的 vLLM wheels 的 pip 依赖清单")
    install.add_argument("--vllm-wheelhouse", type=Path,
                         help="用于离线安装的完整 vLLM wheels 目录")
    parser.add_argument("--backend", choices=("auto", "cuda", "ascend"), default="auto")
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1)
    parser.add_argument("--max-model-len", type=positive_int,
                        help="上下文上限。直接推理默认 4096，JiuwenSwarm 默认 16384，本地开发环境 Agent 默认 32768")
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--evaluator", choices=("direct", "jiuwenswarm"),
                        help="agent-baseline 和 experiment 默认使用 JiuwenSwarm")
    agent_runtime = parser.add_mutually_exclusive_group()
    agent_runtime.add_argument("--jiuwenswarm-bin-dir", type=Path,
                               help="包含已安装的 jiuwenswarm-init 和 jiuwenswarm-process 的目录")
    agent_runtime.add_argument("--jiuwenswarm-wheelhouse", type=Path,
                               help="离线安装 WorkSwarm 及其依赖的 wheels 目录或含 wheels/ 的 ZIP")
    parser.add_argument("--jiuwenswarm-precision-policy", choices=("placeholder",),
                        help="BF16 Agent 基线发送 Feilian 的任务级 KV 精度提示")
    parser.add_argument("--agent-timeout", type=positive_int, default=180,
                        help="每个 JiuwenSwarm 任务的超时秒数")
    parser.add_argument("--startup-timeout", type=positive_int, default=900,
                        help="每个 vLLM 实例等待 /v1/models 就绪的秒数")
    probe = parser.add_argument_group("capability 模式")
    probe.add_argument("--inventory-only", action="store_true", help="只检查硬件和 vLLM 环境，无需模型资产")
    probe.add_argument("--kv-cache-dtypes", type=capability.kv_cache_dtypes, default=capability.DEFAULT_KV_DTYPES,
                       help="按顺序试跑的 vLLM KV dtype，逗号分隔")
    probe.add_argument("--probe-contexts", type=capability.context_lengths, default=(),
                       help="额外探测的固定输入 token 数，逗号分隔")
    probe.add_argument("--probe-block-size", type=positive_int, default=128)
    probe.add_argument("--probe-output-tokens", type=positive_int, default=8)
    probe.add_argument("--probe-timeout", type=positive_int, default=180,
                       help="每个能力探测 HTTP 请求的超时秒数")
    probe.add_argument("--probe-serving", choices=("eager", "prefix", "graph"), default="eager")
    probe.add_argument("--probe-model-runner", choices=("1", "2", "auto"), default="1")
    probe.add_argument("--speculative-config", type=capability.json_object,
                       help="能力探测使用的 vLLM speculative config，JSON 对象")
    probe.add_argument("--vllm-python", type=Path,
                       help="vLLM 启动器实际使用的 Python，用于记录运行时能力")
    parser.add_argument("--tool-call-parser", help="Agent 使用的 vLLM 工具调用解析器")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--output-to-logs", action="store_true",
                        help="将全部评测结果写入日志目录，未指定日志目录时使用 ./logs")
    return parser


def main():
    parser = build_parser()
    args, assets = parse_task_args(parser)
    use_dev_profile = args.profile == dev_profile.PROFILE
    logical_devices = ""
    if use_dev_profile:
        try:
            dev_profile.apply_defaults(args)
        except ValueError as error:
            parser.error(str(error))
        if args.backend == "ascend":
            try:
                logical_devices = dev_profile.configure_devices(os.environ)
                if logical_devices and args.mode != "check" and not args.inventory_only:
                    count = len(dev_profile.device_ids(logical_devices))
                    if args.tensor_parallel_size > count:
                        parser.error(f"TP={args.tensor_parallel_size} 超过当前可见的 {count} 张逻辑 NPU")
            except ValueError as error:
                parser.error(str(error))
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    args.mode = args.mode or "dual"
    reference = "fp16" if args.model_dtype == "float16" else "bf16"
    args.baseline_precisions = args.baseline_precisions or [reference, "int8"]
    if args.model_dtype is None:
        uses_fp16 = args.mode == "agent-baseline" and "fp16" in args.baseline_precisions
        args.model_dtype = "float16" if uses_fp16 else "bfloat16"
    if args.mode == "agent-baseline":
        incompatible = "bf16" if args.model_dtype == "float16" else "fp16"
        if incompatible in args.baseline_precisions:
            parser.error(f"{incompatible} 的 auto KV 与 model_dtype={args.model_dtype} 不匹配")
    elif args.baseline_parallelism != 1 or args.npu_devices:
        parser.error("baseline_parallelism 和 npu_devices 仅用于 mode=agent_baseline")
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = 0.85
    agent_modes = {"experiment", "agent-baseline"}
    evaluator = args.evaluator or ("jiuwenswarm" if args.mode in agent_modes else "direct")
    log_dir = args.log_dir or os.environ.get("LOG_DIR")
    output_dir = args.output_dir or os.environ.get("OUTPUT_DIR") or os.environ.get("OUT")
    if args.output_to_logs:
        log_dir = log_dir or Path("logs")
        output_dir = log_dir
    elif output_dir is None and use_dev_profile:
        try:
            output_dir = dev_profile.output_dir(args.mode, evaluator)
        except ValueError as error:
            parser.error(str(error))
    install_source = args.vllm_requirements or args.vllm_wheelhouse
    if args.runtime_source == "image" and (install_source or args.vllm_asset_arg):
        parser.error("runtime_source=image 时请省略 vLLM 安装和运行环境资产参数")
    if install_source and args.vllm_path is not None:
        parser.error("vLLM 安装参数与 --vllm-path 只能选择一种")
    if args.jiuwenswarm_precision_policy:
        single_bf16 = args.mode == "baseline" or (
            args.mode == "agent-baseline" and args.baseline_precisions == ["bf16"]
        )
        if evaluator != "jiuwenswarm" or not single_bf16 or args.model_dtype != "bfloat16":
            parser.error("--jiuwenswarm-precision-policy 需要 JiuwenSwarm 单档 BF16 基线")
    if args.mode == "agent-baseline" and args.evaluator == "direct":
        parser.error("--mode agent-baseline 使用 JiuwenSwarm 评测器")
    if args.speculative_config is not None and args.mode != "capability":
        parser.error("--speculative-config 当前用于 capability 模式")
    if args.inventory_only and args.mode != "capability":
        parser.error("--inventory-only 需要 --mode capability")

    model, config = None, {}
    if args.mode != "check" and not args.inventory_only:
        if not 0 < args.gpu_memory_utilization <= 1:
            parser.error("--gpu-memory-utilization 必须在 (0, 1] 内")
        try:
            model = model_path(args, assets).resolve()
            config = json.loads((model / "config.json").read_text(encoding="utf-8"))
            if args.mode != "capability":
                data = dataset_path(args, assets).resolve()
                read_dataset = load_baseline_items if args.mode == "agent-baseline" else load_items
                samples = len(read_dataset(data))
        except (OSError, ValueError) as error:
            parser.error(str(error))

    backend = args.backend
    try:
        source = vllm_asset_path(install_source or args.vllm_path, args.vllm_asset_arg, assets)
        if install_source:
            command, backend = install_vllm(source, args.vllm_wheelhouse is not None, backend)
        else:
            command = vllm_command(source)
    except ValueError as error:
        parser.error(str(error))
    if args.mode == "check":
        output_dir = Path(output_dir) if output_dir else None
        if source is not None:
            runtime = None
            if use_dev_profile:
                runtime = {
                    "profile": args.profile,
                    "benchmark_python": sys.executable,
                    "ascend_visible_devices": os.environ.get("ASCEND_VISIBLE_DEVICES"),
                    "logical_npu_ids": dev_profile.device_ids(logical_devices) if logical_devices else None,
                }
            return check_vllm_command(command, output_dir, runtime=runtime)
        return check_environment(output_dir)

    if args.mode == "capability":
        backend = "ascend" if backend == "auto" else backend
        try:
            if backend == "ascend" and not use_dev_profile:
                logical_devices = dev_profile.configure_devices(os.environ)
            if (model is not None and logical_devices
                    and len(dev_profile.device_ids(logical_devices)) < args.tensor_parallel_size):
                raise ValueError(f"TP={args.tensor_parallel_size} 超过当前可见的 NPU 数")
            args.max_model_len = args.max_model_len or 4096
            if model is not None and args.probe_output_tokens < 2:
                raise ValueError("连续解码探测至少需要两个输出 token")
            longest_input = max((args.probe_block_size + 3, *args.probe_contexts))
            if model is not None and longest_input + args.probe_output_tokens > args.max_model_len:
                raise ValueError("能力探测的输入和输出 token 总数超过 --max-model-len")
        except ValueError as error:
            parser.error(str(error))
        output_path = Path(output_dir or "/output").resolve()
        return capability.run(args, command, model, config, backend, output_path,
                              Path(log_dir or output_path).resolve())

    if backend == "auto":
        backend = "ascend" if importlib.util.find_spec("vllm_ascend") else "cuda"
    try:
        baseline_devices = baseline_device_list(args, backend, logical_devices)
    except ValueError as error:
        parser.error(str(error))

    max_model_len = args.max_model_len or (16384 if evaluator == "jiuwenswarm" else 4096)
    qwen35 = config.get("model_type", "").startswith("qwen3_5")
    tool_parser = args.tool_call_parser or ("qwen3_coder" if qwen35 else "")
    output_path = str(Path(output_dir or "/output").resolve())
    log_path = str(Path(log_dir or output_path).resolve())
    agent_bin_dir = args.jiuwenswarm_bin_dir
    if not agent_bin_dir and not args.jiuwenswarm_wheelhouse:
        agent_bin_dir = os.environ.get("MIXKV_AGENT_BIN_DIR")
        if not agent_bin_dir and use_dev_profile:
            try:
                agent_bin_dir = dev_profile.agent_bin_dir()
            except ValueError as error:
                parser.error(str(error))
    print(
        f"mode={args.mode} evaluator={evaluator} backend={backend} TP={args.tensor_parallel_size}\n"
        f"vllm_cli={command[-1]}\n"
        f"model={model}\ndataset={data} ({samples} 条)\n"
        f"output={output_path}\nlogs={log_path}",
        flush=True,
    )
    env = dict(
        os.environ,
        MODE=args.mode,
        MODEL=str(model),
        DATA=str(data),
        OUT=output_path,
        OUTPUT_DIR=output_path,
        LOG_DIR=log_path,
        MIXKV_PROFILE=args.profile or "",
        MIXKV_PYTHON=sys.executable,
        MIXKV_LOGICAL_DEVICES=logical_devices,
        MIXKV_BACKEND=backend,
        MIXKV_MODEL_DTYPE=args.model_dtype,
        MIXKV_QUANTIZATION=args.quantization or "",
        MIXKV_TP=str(args.tensor_parallel_size),
        MIXKV_MAX_LEN=str(max_model_len),
        MIXKV_MEMORY=str(args.gpu_memory_utilization),
        MIXKV_DISABLE_THINKING=str(int(qwen35)),
        MIXKV_TOOL_CALL_PARSER=tool_parser,
        MIXKV_EVALUATOR=evaluator,
        MIXKV_AGENT_TIMEOUT=str(args.agent_timeout),
        MIXKV_STARTUP_TIMEOUT=str(args.startup_timeout),
        MIXKV_AGENT_BIN_DIR=str(Path(agent_bin_dir).resolve()) if agent_bin_dir else "",
        MIXKV_AGENT_WHEELHOUSE=str(args.jiuwenswarm_wheelhouse.resolve()) if args.jiuwenswarm_wheelhouse else "",
        MIXKV_AGENT_PRECISION_POLICY=args.jiuwenswarm_precision_policy or "",
        MIXKV_BASELINE_PRECISIONS=" ".join(args.baseline_precisions),
        MIXKV_BASELINE_PARALLELISM=str(args.baseline_parallelism),
        MIXKV_BASELINE_DEVICES=baseline_devices,
        MIXKV_BASELINE_STAGE="",
        MIXKV_BASELINE_SERVE_HELP="",
        MIXKV_BASELINE_REPEATS=str(args.baseline_repeats),
    )
    run_script = str(Path(__file__).resolve().with_name("run.sh"))
    os.execve("/bin/bash", ["bash", run_script, *command], env)


if __name__ == "__main__":
    raise SystemExit(main())
