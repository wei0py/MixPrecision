"""Activate the vLLM runtime shipped with the WiseMLOps data asset."""
import importlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

RUNTIME_NAME = "vllm_runtime"
DISTRIBUTIONS = ("vllm", "vllm_ascend")


def wheels_in(runtime):
    wheelhouse = runtime / "wheelhouse"
    wheels = []
    for name in DISTRIBUTIONS:
        matches = sorted(wheelhouse.glob(f"{name}-*.whl"))
        if len(matches) != 1:
            raise ValueError(f"{wheelhouse} 中应恰好有一个 {name} wheel，当前有 {len(matches)} 个")
        wheels.extend(matches)
    return wheels


def site_is_complete(site):
    return all((site / name / "__init__.py").is_file() for name in DISTRIBUTIONS)


def resolve_source(runtime_dir, dataset_ref):
    explicit = runtime_dir or os.environ.get("VLLM_RUNTIME_DIR")
    if explicit:
        return Path(explicit).resolve()

    candidates = []
    if dataset_ref:
        dataset = Path(dataset_ref)
        if dataset.suffix.lower() == ".zip":
            candidates.append(dataset)
        else:
            candidates.append((dataset if dataset.is_dir() else dataset.parent) / RUNTIME_NAME)
    candidates.extend((
        Path("/opt/huawei/dataset/dataset/vllm_runtime"),
        Path("/opt/huawei/dataset/dataset.zip"),
        Path("/data/vllm_runtime"),
        Path("/data/dataset.zip"),
        Path(__file__).resolve().parents[1] / "dataset" / RUNTIME_NAME,
    ))
    existing = next((path.resolve() for path in candidates if path.exists()), None)
    if existing is None:
        raise ValueError("找不到数据资产中的 vllm_runtime，请设置 runtime_dir 为挂载目录或 ZIP 路径")
    return existing


def unpack_runtime(archive, target):
    try:
        with ZipFile(archive) as source:
            root = None
            for info in source.infolist():
                name = PurePosixPath(info.filename)
                if info.is_dir() or RUNTIME_NAME not in name.parts:
                    continue
                prefix_length = name.parts.index(RUNTIME_NAME) + 1
                prefix = name.parts[:prefix_length]
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"运行包 ZIP 中存在无效路径：{info.filename}")
                if root is None:
                    root = prefix
                elif root != prefix:
                    raise ValueError("运行包 ZIP 中存在多个 vllm_runtime 目录")
                relative = name.parts[prefix_length:]
                if not relative:
                    continue
                output = target.joinpath(*relative)
                output.parent.mkdir(parents=True, exist_ok=True)
                with source.open(info) as data, output.open("xb") as stream:
                    shutil.copyfileobj(data, stream)
            if root is None:
                raise ValueError(f"{archive} 中没有 vllm_runtime")
    except BadZipFile as error:
        raise ValueError(f"无效的运行包 ZIP：{archive}") from error
    return target


def activate_runtime(work, source):
    if source.is_file() and source.suffix.lower() == ".zip":
        runtime = unpack_runtime(source, work / RUNTIME_NAME)
    elif source.is_dir():
        nested = source / RUNTIME_NAME
        runtime = nested if nested.is_dir() else source
    else:
        raise ValueError(f"运行包路径不可读取：{source}")

    site = runtime / "site-packages"
    if not site_is_complete(site):
        wheels = wheels_in(runtime)
        site = work / "site-packages"
        print(f"从数据资产离线安装运行包：{', '.join(path.name for path in wheels)}", flush=True)
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                            "--no-index", "--no-deps", "--target", str(site), *map(str, wheels)],
                           check=True)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"离线安装 vLLM wheel 失败，退出码 {error.returncode}") from error

    site = site.resolve()
    sys.path.insert(0, str(site))
    importlib.invalidate_caches()
    origins = {}
    for name in DISTRIBUTIONS:
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        if origin is None or not origin.is_relative_to(site):
            raise ValueError(f"{name} 未从数据资产加载，实际路径 {origin}")
        origins[name] = str(origin)

    bin_dir = work / "bin"
    bin_dir.mkdir()
    launcher = bin_dir / "vllm"
    launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -P -m vllm.entrypoints.cli.main "$@"\n',
                        encoding="utf-8")
    launcher.chmod(0o755)
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(site) + (os.pathsep + previous if previous else "")
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", os.defpath)
    result = {"source": str(source), "site_packages": str(site), "vllm_cli": str(launcher),
              "module_origins": origins}
    os.environ["MIXKV_RUNTIME_OVERLAY"] = json.dumps(result)
    print(f"数据资产运行包 {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result
