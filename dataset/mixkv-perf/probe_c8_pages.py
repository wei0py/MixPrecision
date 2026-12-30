"""Scan native INT8 paged single-token FIA layouts and tiling on identical histories."""

import argparse
import json
from statistics import median

import torch
import torch_npu as npu
from probe_decode_fia import bench


def scan(batch, length, offset, widths=False):
    torch.manual_seed(129 + offset)
    n = length + offset
    count = batch * 3 // 4
    padded = ((n + 511) // 512) * 512
    lens = [n - 2 * i for i in range(count)]
    q = torch.randn(count, 16, 256, device="npu", dtype=torch.bfloat16)
    scales = [
        torch.rand(4, 256, device="npu", dtype=torch.bfloat16) * 0.02 + 0.01
        for _ in range(2)
    ]
    planes = [
        torch.randint(-100, 100, (count * padded, 1024), device="npu", dtype=torch.int8)
        for _ in scales
    ]
    units = torch.randperm(count * padded // 512, dtype=torch.int32).view(count, -1)
    graphs = {}
    errors = {}
    ref = None
    tables = {}
    for tile in (512,) if widths else (128, 256, 512):
        ratio = 512 // tile
        tables[tile] = (
            (units[..., None] * ratio + torch.arange(ratio, dtype=torch.int32))
            .flatten(1)
            .npu()
        )
        choices = [(False, min(12, count))]
        if widths:
            choices += [
                (False, w)
                for w in range((count + 3) // 4, count + 1)
                if w != min(12, count)
            ]
        else:
            choices += [(True, min(12, count))]
        for layout in ("BNSD",) if widths else ("BNSD", "BSND", "BSH"):
            for v2, width in choices:

                def run(tile=tile, layout=layout, v2=v2, width=width):
                    out = torch.empty_like(q)
                    for start in range(0, count, width):
                        end = min(start + width, count)
                        x = q[start:end]
                        x = (
                            x.unsqueeze(2)
                            if layout == "BNSD"
                            else x.unsqueeze(1)
                            if layout == "BSND"
                            else x.view(-1, 1, 4096)
                        )
                        scale_shape = {
                            "BNSD": (1, 4, 1, 256),
                            "BSND": (1, 1, 4, 256),
                            "BSH": (1, 1024),
                        }[layout]
                        k, v = (a.view(*scale_shape) for a in scales)
                        op = (
                            npu.npu_fused_infer_attention_score_v2
                            if v2
                            else npu.npu_fused_infer_attention_score
                        )
                        options = (
                            {
                                "dequant_scale_key": k,
                                "dequant_scale_value": v,
                                "actual_seq_kvlen": lens[start:end],
                                "num_query_heads": 16,
                                "softmax_scale": 1 / 16,
                            }
                            if v2
                            else {
                                "key_antiquant_scale": k,
                                "value_antiquant_scale": v,
                                "actual_seq_lengths_kv": lens[start:end],
                                "num_heads": 16,
                                "scale": 1 / 16,
                            }
                        )
                        y = op(
                            x,
                            *(a.view(-1, tile, 1024) for a in planes),
                            input_layout=layout,
                            block_table=tables[tile][start:end],
                            block_size=tile,
                            num_key_value_heads=4,
                            inner_precise=1,
                            sparse_mode=0,
                            **options,
                        )[0]
                        out[start:end].copy_(y.reshape(-1, 16, 256))
                    return out

                key = str(width) if widths else f"{tile}/{layout}/{2 if v2 else 1}"
                eager = run()
                if ref is None:
                    ref = eager.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out = run()
                g.replay()
                torch.testing.assert_close(eager, out, atol=0, rtol=0)
                errors[key] = int((out != ref).sum().item())
                graphs[key] = (g, out)
    samples = bench({k: g.replay for k, (g, _) in graphs.items()}, repeats=12)
    print(
        "WIDTH" if widths else "C8",
        json.dumps(
            {
                "batch": batch,
                "length": n,
                "different": errors,
                "us": {k: median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=int, choices=(8, 16, 24, 32))
    p.add_argument("length", type=int, choices=(16384, 32768))
    p.add_argument("--widths", action="store_true")
    a = p.parse_args()
    torch.npu.set_device(0)
    for offset in (96, 1024, 2048):
        scan(a.batch, a.length, offset, a.widths)
