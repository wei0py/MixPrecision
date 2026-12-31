"""Scan BF16/INT8 group counts with 512-row pages and a fixed total batch."""

import argparse
import json
from statistics import median

import torch
import torch_npu as npu
from probe_decode_fia import bench


def scan(batch, length, offset, max_high):
    torch.manual_seed(294 + offset)
    n = length + offset
    blocks = (n + 511) // 512
    lens = [n - 2 * i for i in range(batch)]
    q = torch.randn(batch, 16, 256, device="npu", dtype=torch.bfloat16)
    shapes = (batch * blocks, 512, 1024)
    codes = [
        torch.randint(-100, 100, shapes, dtype=torch.int8, device="npu")
        for _ in range(2)
    ]
    scales = [
        torch.rand(1, 4, 1, 256, dtype=q.dtype, device=q.device) * 0.02 + 0.01
        for _ in codes
    ]
    high = [x.bfloat16() / 32 for x in codes]
    table = (
        torch.randperm(batch * blocks, dtype=torch.int32).reshape(batch, blocks).npu()
    )
    graphs = {}
    errors = {}
    for count in range(1, max_high + 1):

        def run(count=count):
            out = torch.empty_like(q)
            width = 12 if batch - count in (18, 24) else batch - count
            for start, end in [(0, count)] + [
                (i, min(batch, i + width)) for i in range(count, batch, width)
            ]:
                low = start >= count
                kwargs = {
                    "input_layout": "TND",
                    "actual_seq_lengths": list(range(1, end - start + 1)),
                }
                if low:
                    kwargs = {
                        "input_layout": "BNSD",
                        "key_antiquant_scale": scales[0],
                        "value_antiquant_scale": scales[1],
                        "inner_precise": 1,
                    }
                x = q[start:end]
                y = npu.npu_fused_infer_attention_score(
                    x.unsqueeze(2) if low else x,
                    *(codes if low else high),
                    block_table=table[start:end],
                    block_size=512,
                    actual_seq_lengths_kv=lens[start:end],
                    num_heads=16,
                    num_key_value_heads=4,
                    scale=1 / 16,
                    sparse_mode=0,
                    **kwargs,
                )[0]
                out[start:end].copy_(y.reshape_as(x))
            return out

        eager = run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out = run()
        graph.replay()
        torch.testing.assert_close(eager, out, atol=0, rtol=0)
        graphs[count] = (graph, out)
    base = batch // 4
    for count, (_, out) in graphs.items():
        ref = graphs[base][1]
        changed = (out != ref).flatten(1).any(1)
        changed[min(count, base) : max(count, base)] = False
        errors[count] = int(changed.sum().item())
    samples = bench({k: g.replay for k, (g, _) in graphs.items()}, repeats=12)
    print(
        "MIX_SCAN",
        json.dumps(
            {
                "batch": batch,
                "length": length,
                "offset": offset,
                "changed_rows": errors,
                "us": {k: median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=int, choices=(8, 16, 24, 32))
    p.add_argument("length", type=int, choices=(16384, 32768))
    p.add_argument("max_high", type=int)
    a = p.parse_args()
    if not a.batch // 4 <= a.max_high < a.batch:
        p.error("Need a mixed batch including the quarter-BF16 reference")
    torch.npu.set_device(0)
    for offset in (96, 1024, 2048, 3072, 4096):
        scan(a.batch, a.length, offset, a.max_high)
