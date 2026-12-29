"""Defaults and device mapping for the local 910B Feilian development environment."""

import os
import sys
from pathlib import Path


PROFILE = "dev"
MODEL_NAME = "Qwen3.5-4B"


def _required_path(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"请设置 {name}")
    return Path(value)


def model_dir():
    return _required_path("MIXKV_DEV_MODEL_DIR") / MODEL_NAME


def dev_root():
    return _required_path("MIXKV_DEV_ROOT")


def device_ids(value):
    fields = [field.strip() for field in value.split(",")]
    if not all(field.isascii() and field.isdecimal() for field in fields):
        raise ValueError(f"NPU 设备列表应为逗号分隔的整数：{value!r}")
    ids = [int(field) for field in fields]
    if len(ids) != len(set(ids)):
        raise ValueError(f"NPU 设备列表包含重复编号：{value!r}")
    return ids


def configure_devices(env):
    """Return available logical IDs and correct any physical runtime mask."""
    physical_mask = env.get("ASCEND_VISIBLE_DEVICES", "").strip()
    if not physical_mask or physical_mask.lower() == "all":
        return env.get("ASCEND_RT_VISIBLE_DEVICES", "")

    physical_ids = device_ids(physical_mask)
    logical_ids = list(range(len(physical_ids)))
    runtime_mask = env.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not runtime_mask:
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        return ",".join(map(str, logical_ids))

    runtime_ids = device_ids(runtime_mask)
    if all(device in logical_ids for device in runtime_ids) and runtime_ids != physical_ids:
        logical_mask = ",".join(map(str, runtime_ids))
        env["ASCEND_RT_VISIBLE_DEVICES"] = logical_mask
        return logical_mask
    if not all(device in physical_ids for device in runtime_ids):
        raise ValueError(f"ASCEND_RT_VISIBLE_DEVICES={runtime_mask} 超出已分配的逻辑 NPU 范围 "
                         f"0–{logical_ids[-1]}，物理分配为 {physical_mask}")

    mapped = [physical_ids.index(device) for device in runtime_ids]
    logical_mask = ",".join(map(str, mapped))
    if mapped == logical_ids:
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    else:
        env["ASCEND_RT_VISIBLE_DEVICES"] = logical_mask
    if runtime_ids != mapped:
        print(f"Ascend NPU 物理分配 {physical_mask}，运行时使用逻辑设备 {logical_mask}。",
              file=sys.stderr, flush=True)
    return logical_mask


def apply_defaults(args):
    args.mode = args.mode or "agent-baseline"
    args.baseline_precisions = args.baseline_precisions or ["bf16"]
    if args.evaluator is None and args.mode in {"agent-baseline", "experiment"}:
        args.evaluator = "jiuwenswarm"
    if args.max_model_len is None:
        # JiuwenSwarm's system prompt and tool schemas alone exceed 4K tokens.
        args.max_model_len = 32768 if args.evaluator == "jiuwenswarm" else 4096
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = 0.5
    if args.backend == "auto":
        args.backend = "ascend"
    if not (args.vllm_path or args.vllm_asset_arg or args.vllm_requirements or args.vllm_wheelhouse):
        args.vllm_path = _required_path("MIXKV_DEV_CONDA_ENVS") / "feilian910"


def agent_bin_dir():
    return dev_root() / "jiuwenswarm-venv" / "bin"


def output_dir(mode, evaluator):
    runs = dev_root() / "mixkv"
    if mode == "check":
        return runs / "out-feilian-check"
    if mode == "capability":
        return runs / "out-feilian-capability"
    if evaluator == "jiuwenswarm":
        return runs / "out-feilian-jiuwen"
    return runs / "out-feilian-direct"
