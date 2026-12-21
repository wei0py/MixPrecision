"""Collect the software and ABI information needed to compare Ascend images."""
import importlib.metadata
import importlib.util
import platform
import re
import sys
import sysconfig
from pathlib import Path

PACKAGES = {
    "vllm": "vllm",
    "vllm-ascend": "vllm_ascend",
    "vllm-omni": "vllm_omni",
    "torch": "torch",
    "torch-npu": "torch_npu",
    "triton": "triton",
    "triton-ascend": "triton",
    "transformers": "transformers",
    "tokenizers": "tokenizers",
    "safetensors": "safetensors",
    "numpy": "numpy",
    "pydantic": "pydantic",
    "uvloop": "uvloop",
    "packaging": "packaging",
}
CORE_PACKAGES = ("vllm", "vllm-ascend", "vllm-omni", "torch-npu")
ASCEND_ENV_KEYS = (
    "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_CANN_HOME", "ASCEND_OPP_PATH",
    "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "RANK_SIZE", "LOCAL_WORLD_SIZE",
)
VERSION_KEYS = {
    "version", "packagename", "packageversion", "cannversion", "runtimeversion",
    "toolkitversion", "driverversion", "firmwareversion", "compatibility",
    "compatibleversion", "innerversion", "innerversionid", "versiondir", "requiredvers",
}
LIBRARY_PREFIXES = (
    "libascendcl.", "libascend_hal.", "libhccl.", "libnnopbase.", "libopapi.",
    "libacl", "libge_runner.", "libtorch", "libstdc++.", "libc.so",
)


def system_inventory():
    try:
        os_info = platform.freedesktop_os_release()
    except OSError:
        os_info = {}
    libc, libc_version = platform.libc_ver()
    return {
        "os": os_info.get("PRETTY_NAME"),
        "kernel": platform.release(),
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "python_soabi": sysconfig.get_config_var("SOABI"),
        "wheel_platform": sysconfig.get_platform(),
        "libc": {"name": libc or None, "version": libc_version or None},
    }


def package_inventory():
    packages = {}
    requirements = {}
    for name, module in PACKAGES.items():
        info = {}
        packages[name] = info
        try:
            spec = importlib.util.find_spec(module)
            info["module_file"] = spec.origin if spec else None
        except (ImportError, ValueError) as error:
            info["module_lookup_error"] = str(error)
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            info["version"] = None
            continue
        wheel = dist.read_text("WHEEL") or ""
        info.update(version=dist.version, installed_at=str(dist.locate_file("")),
                    requires_python=dist.metadata.get("Requires-Python"),
                    wheel_tags=[line.partition(":")[2].strip() for line in wheel.splitlines()
                                if line.startswith("Tag:")])
        if name in CORE_PACKAGES:
            requirements[name] = dist.requires or []
    return packages, declared_stack_requirements(packages, requirements)


def declared_stack_requirements(packages, requirements):
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return {"status": "unavailable", "reason": "缺少 packaging，无法解析包元数据依赖"}

    entries = []
    for source, entries_raw in requirements.items():
        for raw in entries_raw:
            try:
                requirement = Requirement(raw)
                name = re.sub(r"[-_.]+", "-", requirement.name.lower())
                if name not in packages:
                    continue
                if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                    continue
                version = packages[name].get("version")
                matches = None
                if not requirement.url:
                    matches = bool(version and requirement.specifier.contains(version, prereleases=True))
                entries.append({"source": source, "package": name, "installed": version,
                                "specifier": str(requirement.specifier), "matches": matches})
            except ValueError:
                continue
    return {"status": "metadata_only", "entries": entries}


def ascend_inventory(env, install_root=Path("/usr/local/Ascend")):
    selected = {key: env[key] for key in ASCEND_ENV_KEYS if env.get(key)}
    roots = [Path(env[key]) for key in ASCEND_ENV_KEYS[:3] if env.get(key)]
    if env.get("ASCEND_OPP_PATH"):
        roots.append(Path(env["ASCEND_OPP_PATH"]).parent)
    roots.extend((install_root / "cann", install_root / "ascend-toolkit"))
    arch = platform.machine()
    candidates = []
    for root in roots:
        for base in (root, root / "latest"):
            candidates.extend((base / "version.info", base / "ascend_toolkit_install.info",
                               base / f"{arch}-linux" / "ascend_toolkit_install.info"))
    candidates.extend(install_root / component / "version.info" for component in ("driver", "firmware"))
    candidates.append(install_root / "nnal/atb/latest/version.info")
    files = {}
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file():
                continue
            seen.add(resolved)
            with resolved.open(encoding="utf-8", errors="replace") as stream:
                version_fields = {}
                for line in stream.read(16_384).splitlines():
                    match = re.match(r"^\s*([a-zA-Z][\w -]*)\s*[:=]\s*(.+?)\s*$", line)
                    if match and re.sub(r"[-_ ]+", "", match[1].lower()) in VERSION_KEYS:
                        version_fields[match[1].strip()] = match[2][:300]
            files[str(resolved)] = version_fields
        except (OSError, RuntimeError):
            continue
    return {"environment": selected, "version_files": files}


def loaded_runtime_libraries(maps=Path("/proc/self/maps")):
    libraries = set()
    try:
        with maps.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                fields = line.rstrip().split(maxsplit=5)
                if len(fields) == 6 and fields[5].startswith("/"):
                    lib = fields[5]
                    if Path(lib).name.startswith(LIBRARY_PREFIXES):
                        libraries.add(lib)
    except OSError:
        pass
    return sorted(libraries)
