"""Check MixKV append diagnostics on CPU against a trusted vLLM-Ascend checkout."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_storage(probe, mix, hnd, precision):
    layout = probe.build_page_layout([129], 128)
    pages, offsets = layout.slots // 128, layout.slots % 128
    rng = torch.Generator().manual_seed(47)
    history = torch.randn(2, 1, 129, 4, 256, generator=rng, dtype=torch.bfloat16)
    current = torch.randn(2, 1, 4, 256, generator=rng, dtype=torch.bfloat16)
    current[:, 0, :, 0] = 127 if precision == "int8" else 7
    caches = probe.allocate_caches(layout.num_pages, 128, 4, 256, hnd, "cpu")
    probe.write_history(caches, history, layout, [129], [precision], 128)
    for cache, data in zip(caches, current, strict=True):
        mix.write_quantized(cache, pages, offsets, data, precision)
    reference = probe.clone_caches(caches)
    counts = [cache[1].isnan().sum().item() for cache in caches]
    print("hnd", hnd, precision, "BF16 NaN patterns in history", counts, flush=True)
    assert probe.assert_cache_bytes(caches, reference, pages, offsets, [precision], "copy")["within_tolerance"]
    # Reverse page order: page 1 holds history and page 0 contains the current row at offset 0.
    for idx in ((1, 0, 0, 0), (0, 1, 0, 0)):
        fault = probe.clone_caches(caches)
        fault[0].view(torch.int16)[idx] ^= 1
        try:
            probe.assert_cache_bytes(fault, reference, pages, offsets, [precision], "fault")
        except RuntimeError as error:
            assert "history or unused" in str(error)
        else:
            raise AssertionError(f"Missed bit flip at {idx}")


def check_rounding(mix, value, distance):
    pages = offsets = torch.tensor([0])
    batch = SimpleNamespace(pages=pages, offsets=offsets, query_rows=None, precision="int8")
    plan = SimpleNamespace(writes=[batch], query_ends=[1])
    data = torch.zeros(1, 4, 256, dtype=torch.bfloat16)
    data[0, :, 0] = 127  # Unit scale.
    data[0, 0, 1] = 0.5  # Matching tie should have no effect.
    data[0, 0, 2:4] = value
    caches = [torch.zeros(1, 1, 4, 256, dtype=torch.bfloat16) for _ in range(2)]
    for cache in caches:
        mix.write_quantized(cache, pages, offsets, data, "int8")
    codes, _ = mix._page_views(caches[1], "int8")
    codes[0, 0, 0, 2:4] += 1
    try:
        mix._verify_fused_write(data, data, caches, plan)
    except RuntimeError as error:
        assert "code_mismatch=2," in str(error)
        assert f"max_mismatch_distance_to_half={distance}," in str(error), str(error)
    else:
        raise AssertionError("The 2/1024 mismatch gate must still fail")


def main(root):
    torch.set_num_threads(1)
    arena = SimpleNamespace(STORAGE_PRECISIONS=("bf16", "int8", "int4"), units_for_precision=None)
    with patch.dict(sys.modules, {"vllm_ascend.core.mixed_kv_arena": arena}):
        mix = load("vllm_ascend.attention.mixed_kv", root / "vllm_ascend/attention/mixed_kv.py")
        probe = load("append_probe", root / "benchmarks/mixed_kv_append.py")
        for hnd in (False, True):
            for precision in ("int8", "int4"):
                check_storage(probe, mix, hnd, precision)
        check_rounding(mix, 1.5, 0.0)
        check_rounding(mix, 1.25, 0.25)
    print("4 storage cases, 8 injected bit flips and 2 rounding diagnostics passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
