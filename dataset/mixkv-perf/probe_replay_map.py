"""Time the original and fused refresh of graph-owned paged KV metadata."""

import json
import statistics
import time
from types import SimpleNamespace as NS

import torch
from vllm_ascend.attention.experimental_nd import groups
from vllm_ascend.ops.triton.packed_replay_map import refresh, row_order


def run(b, n):
    blocks = (n + 639) // 640
    addresses = torch.arange(
        (b * blocks + 1) * 2, device="npu", dtype=torch.int32
    ).view(-1, 2)
    ids = list(range(b))
    step = NS(
        request_ids=ids,
        formats={i: ("int8" if i >= b // 4 else "bf16", False) for i in ids},
        packed=NS(addresses=addresses, kernel_block_size=128),
    )
    logical = torch.arange(b * blocks).view(b, -1) + 1
    table = (logical[..., None] * 5 + torch.arange(5)).flatten(1).int().npu()
    attn = NS(
        seq_lens_list=[n] * b,
        slot_mapping=(logical[:, -1] * 640 + (n - 1) % 640).npu(),
        block_tables=table,
    )
    plans = list(groups(step, attn, 640, 0))
    order = row_order(step, plans)
    indices = {
        k: torch.tensor(rows, device="npu", dtype=torch.int32)
        for k, rows in order.items()
    }

    def direct():
        return refresh(step, attn, plans, order, indices)

    def orig():
        for old, new in zip(plans, groups(step, attn, 640, 0), strict=True):
            old[2].copy_(new[2])
            old[3].copy_(new[3])

    direct()
    for a, c in zip(plans, groups(step, attn, 640, 0), strict=True):
        for i in (2, 3):
            torch.testing.assert_close(a[i], c[i], rtol=0, atol=0)
    times = [[], []]
    for i in range(6):
        for j in [1, 0] if i % 2 else [0, 1]:
            fn = [orig, direct][j]
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(50):
                fn()
            torch.npu.synchronize()
            if i:
                times[j].append((time.perf_counter() - start) * 20000)
    print("MAP", json.dumps([b, n, *map(statistics.median, times)]), flush=True)


if __name__ == "__main__":
    torch.npu.set_device(0)
    for b in (8, 16, 24, 32):
        for n in (16384, 32768):
            run(b, n)
