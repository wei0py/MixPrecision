"""Compare two trusted mixed_kv.py files on CPU without loading the Ascend runtime."""

import importlib.util
import random
import statistics
import sys
import timeit
from dataclasses import fields, is_dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # The planner only uses the arena's format order, never its storage manager.
    arena = SimpleNamespace(STORAGE_PRECISIONS=("bf16", "int8", "int4"), units_for_precision=None)
    with patch.dict(sys.modules, {name: module, "vllm_ascend.core.mixed_kv_arena": arena}):
        spec.loader.exec_module(module)
    return module


def check(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, check_stride=True)
    elif is_dataclass(left):
        for field in fields(left):
            check(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            check(a, b)
    else:
        assert left == right, (left, right)


def inputs(lengths, block, tile, mixed=False, write=True, verify=False):
    count = len(lengths)
    ids = tuple(str(row) for row in range(count))
    formats = ("int4", "bf16", "int8") if mixed else ("int8",)
    step = SimpleNamespace(
        request_ids=ids, decode_request_ids=ids,
        formats={r: (formats[i % len(formats)], False) for i, r in enumerate(ids)},
        fuse_decode_kv_write=write, verify_fused_decode_kv=verify,
    )
    metadata = SimpleNamespace(
        seq_lens_list=lengths, actual_seq_lengths_q=list(range(1, count + 1)),
        block_tables=torch.zeros((count, (max(lengths) + block - 1) // block), dtype=torch.int32),
        slot_mapping=torch.arange(count, dtype=torch.int32) * block + 1,
    )
    return step, metadata, block, tile


def main(original, candidate):
    torch.set_num_threads(1)
    before = load_source("before", original)._make_fused_decode_plan
    after = load_source("after", candidate)._make_fused_decode_plan
    rng = random.Random(39)
    cases = 0
    for block in (128, 640):
        for tile in (16, 32, 64):
            boundaries = [1, tile - 1, tile, tile + 1, block - 1, block, block + 1, 16384]
            lengths_list = [[128 * tile + delta] for delta in (-1, 0, 1)]
            lengths_list += [boundaries, [17, 1, 63]]
            lengths_list += [[rng.randint(1, 4096) for _ in range(rng.randint(1, 24))] for _ in range(8)]
            for lengths in lengths_list:
                for mixed in (False, True):
                    for write, verify in ((False, False), (True, True), (True, False)):
                        args = inputs(lengths, block, tile, mixed, write, verify)
                        plan = after(*args)
                        assert plan is not None
                        check(before(*args), plan)
                        cases += 1
    args = inputs([1024, 2048], 128, 32)
    args[0].formats["0"] = ("int8", True)
    assert before(*args) is None and after(*args) is None
    print(f"{cases} plans matched, conversion fallback matched, torch {torch.__version__}, numpy {np.__version__}")
    for batch, context in ((1, 512), (16, 300), (16, 2048), (16, 4096), (16, 16384)):
        args = inputs([context] * batch, 128, 32)
        samples = {before: [], after: []}
        iterations = max(5, min(200, 2000000 // (batch * context)))
        for fn in samples:
            fn(*args)
        for i in range(10):
            for fn in ((before, after) if i % 2 == 0 else (after, before)):
                seconds = timeit.timeit(lambda: fn(*args), number=iterations)
                samples[fn].append(seconds * 1e6 / iterations)
        a, b = (statistics.median(samples[fn]) for fn in (before, after))
        print(f"c{batch}/{context}  {a:.1f} -> {b:.1f} us per CPU plan  {a / b:.2f}x")


if __name__ == "__main__":
    main(*sys.argv[1:])
