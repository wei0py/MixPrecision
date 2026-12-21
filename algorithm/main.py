import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from evaluate import load_items
from preflight import run_checks
from runtime import activate_runtime, resolve_source

QWEN_MODEL = "Qwen3.5-35B-A3B"
DEFAULT_MODEL_ASSET = "omni_rl_data_zck"
KNOWN_MODEL_ASSETS = {DEFAULT_MODEL_ASSET, "zkl_wulan"}
PLATFORM_DATASET_ROOT = Path("/opt/huawei/dataset")
PLATFORM_ARGUMENT = re.compile(
    r"(?:--)?(ASCEND_PROCESS_LOG|OUTPUT_DIR|LOG_DIR|sys[-_][a-zA-Z0-9_-]+)(?:=(.*))?",
    re.DOTALL,
)


def normalize_task_args(argv, options):
    normalized = []
    index = 0
    boolean_values = {"true": True, "1": True, "yes": True, "on": True,
                      "false": False, "0": False, "no": False, "off": False}
    while index < len(argv):
        token = argv[index]
        index += 1
        name, equals, value = token.removeprefix("--").partition("=")
        name = name.replace("_", "-")
        if name not in options:
            normalized.append(token)
            continue

        flag = f"--{name}"
        if options[name]:
            if not equals and index < len(argv) and argv[index].lower() in boolean_values:
                value = argv[index]
                index += 1
            if not equals and not value:
                normalized.append(flag)
            elif value.lower() not in boolean_values:
                raise ValueError(f"{name.replace('-', '_')} 需要布尔值（true 或 false）")
            elif boolean_values[value.lower()]:
                normalized.append(flag)
        elif equals:
            normalized.append(f"{flag}={value}")
        else:
            normalized.append(flag)
            if index < len(argv) and not argv[index].startswith("--"):
                normalized.append(argv[index])
                index += 1
    return normalized


def is_platform_asset(name, value):
    if not value or not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        return False
    try:
        relative = Path(value).relative_to(PLATFORM_DATASET_ROOT)
    except ValueError:
        return False
    return (
        bool(relative.parts) and ".." not in relative.parts
        and relative.parts[0] in {name, f"{name}.zip"}
    )


def is_argument_boundary(token, next_token, known_assets):
    if PLATFORM_ARGUMENT.fullmatch(token):
        return True
    if token.startswith("-"):
        return not re.fullmatch(r"-\d+", token)
    name, equals, value = token.partition("=")
    return name in known_assets or is_platform_asset(
        name, value if equals else next_token or os.environ.get(name)
    )


def parse_task_args(parser, options):
    try:
        argv = normalize_task_args(sys.argv[1:], options)
    except ValueError as error:
        parser.error(str(error))
    args, extra = parser.parse_known_args(argv)
    selected_assets = {args.model_asset_arg, args.dataset_asset_arg} - {None}
    known_assets = selected_assets | KNOWN_MODEL_ASSETS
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
            if not is_argument_boundary(candidate, following, known_assets):
                value = candidate
                next_index += 1
        mount = value or os.environ.get(name)
        if not match and name not in known_assets and not is_platform_asset(name, mount):
            unknown.append(token)
            continue
        index = next_index

        if name in {"ASCEND_PROCESS_LOG", "OUTPUT_DIR", "LOG_DIR"} and value is not None:
            platform_env[name] = value
        elif name in selected_assets:
            assets[name] = mount
        elif not match:
            ignored_assets.add(name)

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    os.environ.update(platform_env)
    args.ignored_asset_args = sorted(ignored_assets)
    if ignored_assets:
        print(f"未使用的数据资产参数 {', '.join(args.ignored_asset_args)}", flush=True)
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


def main():
    parser = argparse.ArgumentParser(
        description="Run the dual-pool KV precision experiment", allow_abbrev=False
    )
    options = {}

    def add_option(name, group=parser, **kwargs):
        options[name] = kwargs.get("action") == "store_true"
        group.add_argument(f"--{name}", **kwargs)

    add_option("mode", choices=("check", "baseline", "4", "8", "dual", "experiment"),
               default=os.environ.get("MODE", "dual"))
    add_option("model-dir", type=Path)
    add_option("dataset", type=Path)
    add_option("model-asset-arg", default=DEFAULT_MODEL_ASSET,
               help="WiseMLOps 注入的模型资产参数名")
    add_option("model-subpath", help="相对于模型资产根目录的模型路径，允许前导 /")
    add_option("dataset-asset-arg", help="WiseMLOps 注入的评测资产参数名")
    add_option("runtime-dir", type=Path, help="start.sh 使用的 vllm_runtime 目录或数据集 ZIP")
    add_option("runtime-source", choices=("image", "dataset"),
               help="显式从镜像或数据资产选择 vLLM")
    add_option("image-label", help="check 报告中的镜像标签")
    add_option("backend", choices=("auto", "cuda", "ascend"), default="auto")
    add_option("tensor-parallel-size", type=positive_int, default=1)
    add_option("max-model-len", type=positive_int, default=4096)
    add_option("gpu-memory-utilization", type=float, default=0.85)
    add_option("output-dir", type=Path)
    add_option("log-dir", type=Path)
    acceptance = parser.add_mutually_exclusive_group()
    add_option("strict", group=acceptance, action="store_true", help="要求完整验收（默认）")
    add_option("probe-only", group=acceptance, action="store_true",
               help="允许缺少精度证据或无法分组，仍检查执行和输出")
    add_option("min-exact-match", type=float, default=0.0)
    add_option("check-inference", action="store_true", help="check 模式额外运行一条真实 BF16 生成")
    args, assets = parse_task_args(parser, options)
    if not 0 <= args.min_exact_match <= 1:
        parser.error("--min-exact-match 必须在 [0,1] 内")
    output_dir = args.output_dir or os.environ.get("OUTPUT_DIR") or os.environ.get("OUT")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1] 内")
    runtime_work = os.environ.get("MIXKV_RUNTIME_WORK_DIR")
    if args.runtime_source == "image" and args.runtime_dir:
        parser.error("runtime_source=image 时请省略 runtime_dir")
    use_dataset_runtime = args.runtime_source == "dataset" or (
        runtime_work and args.runtime_source != "image"
    )
    if (use_dataset_runtime or args.runtime_dir) and not runtime_work:
        parser.error("数据资产运行包请通过 start.sh 使用")
    if use_dataset_runtime:
        asset_env = os.environ.get(args.dataset_asset_arg) if args.dataset_asset_arg else None
        dataset_ref = args.dataset or assets.get(args.dataset_asset_arg) or asset_env or os.environ.get("DATA")
        try:
            source = resolve_source(args.runtime_dir, dataset_ref)
            activate_runtime(Path(runtime_work), source)
        except (OSError, ValueError) as error:
            report = {"status": "failed", "checks": {
                "runtime_overlay": {"status": "failed", "error": str(error)},
            }}
            message = json.dumps(report, ensure_ascii=False, indent=2)
            print(message, flush=True)
            if args.mode == "check" and output_dir:
                output = Path(output_dir)
                output.mkdir(parents=True, exist_ok=True)
                (output / "env-check.json").write_text(message + "\n", encoding="utf-8")
            return 1
    if args.mode == "check":
        model, model_error = None, None
        provided = (
            args.model_dir or args.model_subpath is not None or args.model_asset_arg in assets
            or os.environ.get(args.model_asset_arg) or os.environ.get("MODEL")
        )
        try:
            candidate = model_path(args, assets)
            if provided or (candidate / "config.json").is_file():
                model = candidate.resolve()
        except (ValueError, OSError) as error:
            model_error = str(error)
        return run_checks(args, model, model_error, output_dir, args.log_dir or os.environ.get("LOG_DIR"))

    if args.check_inference:
        parser.error("--check-inference 仅用于 check 模式")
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
