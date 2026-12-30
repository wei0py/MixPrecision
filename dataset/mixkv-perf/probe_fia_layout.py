"""Compare grouping and INT8 subpage views against the same unsplit decode call."""

import argparse
import json
import statistics

import torch
import torch_npu as npu
from probe_decode_fia import bench


def scan(batch, length, low):
    torch.manual_seed(101)
    count = batch * 3 // 4 if low else batch // 4
    lens = [length - (i * 2) for i in range(count)]
    units = (length + 639) // 640
    table = torch.randperm(count * units, dtype=torch.int32).view(count, units)
    query = torch.randn(count, 16, 256, dtype=torch.bfloat16, device="npu")
    planes = [
        torch.randint(
            -100, 100, (count * units * 640, 1024), device="npu", dtype=torch.int8
        )
        for _ in range(2)
    ]
    scales = [
        torch.rand(1, 4, 1, 256, device="npu", dtype=torch.bfloat16) * 0.02 + 0.01
        for _ in planes
    ]
    if not low:
        planes = [x.bfloat16() / 32 for x in planes]
    graphs = {}
    errors = {}
    tables = {}
    reference = None
    for tile in [128, 320, 160, 64] if low else [320]:
        ratio = 640 // tile
        tables[tile] = (
            (table[..., None] * ratio + torch.arange(ratio, dtype=torch.int32))
            .flatten(1)
            .npu()
        )
        for width in sorted({count, *range((count + 2) // 3, count)}, reverse=True):

            def run(tile=tile, width=width):
                out = torch.empty_like(query)
                for start in range(0, count, width):
                    end = min(count, start + width)
                    q = query[start:end]
                    opts = {
                        "actual_seq_lengths": list(range(1, end - start + 1)),
                        "input_layout": "TND",
                    }
                    if low:
                        q = q.unsqueeze(2)
                        opts = {
                            "input_layout": "BNSD",
                            "key_antiquant_scale": scales[0],
                            "value_antiquant_scale": scales[1],
                            "inner_precise": 1,
                        }
                    y = npu.npu_fused_infer_attention_score(
                        q,
                        *(x.view(-1, tile, 1024) for x in planes),
                        block_table=tables[tile][start:end],
                        block_size=tile,
                        actual_seq_lengths_kv=lens[start:end],
                        num_heads=16,
                        num_key_value_heads=4,
                        scale=1 / 16,
                        sparse_mode=0,
                        **opts,
                    )[0]
                    out[start:end].copy_(y.reshape(-1, 16, 256))
                return out

            value = run()
            if reference is None:
                reference = value.clone()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                out = run()
            g.replay()
            torch.testing.assert_close(out, value, atol=0, rtol=0)
            key = f"{tile}/{width}"
            errors[key] = int(torch.count_nonzero(out != reference).item())
            graphs[key] = (g, out)
        print("TILE", tile, flush=True)
    samples = bench({k: v[0].replay for k, v in graphs.items()}, repeats=8)
    print(
        "SCAN",
        json.dumps(
            {
                "batch": batch,
                "low": low,
                "length": length,
                "different": errors,
                "us": {k: statistics.median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=int, choices=(8, 16, 24, 32))
    p.add_argument("length", type=int)
    a = p.parse_args()
    torch.npu.set_device(0)
    for low in (False, True):
        scan(a.batch, a.length, low)
