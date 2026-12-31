"""Compare sequential and two-stream FIA plus BF16 layouts, without changing INT8 codes."""

import argparse
import json
from statistics import median

import torch
import torch_npu as npu
from probe_decode_fia import bench


def scan(batch, length, offset):
    torch.manual_seed(128 + offset)
    length += offset
    high = batch // 4
    blocks = (length + 639) // 640
    opts = {"dtype": torch.bfloat16, "device": "npu"}
    q = torch.randn(batch, 16, 256, **opts)
    lens = [length - 2 * i for i in range(batch)]
    scales = [torch.rand(1, 4, 1, 256, **opts) * 0.02 + 0.01 for _ in range(2)]
    fp = [torch.randn(high * blocks * 640, 1024, **opts) for _ in range(2)]
    codes = [
        torch.randint(
            -100,
            100,
            ((batch - high) * blocks * 640, 1024),
            device="npu",
            dtype=torch.int8,
        )
        for _ in range(2)
    ]

    def mapping(count, rows):
        pages = torch.randperm(count * blocks * 640 // rows, dtype=torch.int32).view(
            count, -1
        )
        return pages

    def expand(pages, rows, tile):
        ratio = rows // tile
        return (
            (pages[..., None] * ratio + torch.arange(ratio, dtype=torch.int32))
            .flatten(1)
            .npu()
        )

    bf_pages = mapping(high, 320)
    tables = {tile: expand(bf_pages, 320, tile) for tile in (64, 160, 320)}
    table = expand(mapping(batch - high, 640), 640, 128)
    side = torch.npu.Stream()

    def run(layout, tile, parallel):
        out = torch.empty_like(q)
        main = torch.npu.current_stream()
        if parallel:
            side.wait_stream(main)
        with torch.npu.stream(side if parallel else main):
            x = q[:high]
            params = {}
            if layout == "TND":
                params["actual_seq_lengths"] = list(range(1, high + 1))
            else:
                x = x.unsqueeze(2 if layout == "BNSD" else 1)
            y = npu.npu_fused_infer_attention_score(
                x,
                *(k.view(-1, tile, 1024) for k in fp),
                input_layout=layout,
                block_table=tables[tile],
                block_size=tile,
                actual_seq_lengths_kv=lens[:high],
                num_heads=16,
                num_key_value_heads=4,
                scale=1 / 16,
                sparse_mode=0,
                **params,
            )[0]
            out[:high].copy_(y.reshape(-1, 16, 256))
        for i in range(0, batch - high, 12):
            j = min(i + 12, batch - high)
            y = npu.npu_fused_infer_attention_score(
                q[high + i : high + j].unsqueeze(2),
                *(k.view(-1, 128, 1024) for k in codes),
                input_layout="BNSD",
                key_antiquant_scale=scales[0],
                value_antiquant_scale=scales[1],
                inner_precise=1,
                block_table=table[i:j],
                block_size=128,
                actual_seq_lengths_kv=lens[high + i : high + j],
                num_heads=16,
                num_key_value_heads=4,
                scale=1 / 16,
                sparse_mode=0,
            )[0]
            out[high + i : high + j].copy_(y.reshape(-1, 16, 256))
        if parallel:
            main.wait_stream(side)
        return out

    ref = run("TND", 320, False)
    graphs = {}
    different = {}
    for layout in ("TND", "BNSD", "BSND"):
        for tile in (320, 160, 64):
            for parallel in (False, True):
                name = f"{layout}/{tile}/{int(parallel)}"
                eager = run(layout, tile, parallel)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    out = run(layout, tile, parallel)
                graph.replay()
                torch.testing.assert_close(out, eager, rtol=0, atol=0)
                different[name] = int((ref != out).sum().item())
                graphs[name] = (graph, out)
    samples = bench({k: g.replay for k, (g, _) in graphs.items()}, repeats=12)
    for g, out in graphs.values():
        g.replay()
    for key, (_, out) in graphs.items():
        if int((ref != out).sum().item()) != different[key]:
            raise RuntimeError("Unstable replay")
    print(
        "DUAL",
        json.dumps(
            {
                "batch": batch,
                "length": length,
                "different": different,
                "us": {k: median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=int, choices=(8, 16, 24, 32))
    p.add_argument("length", type=int, choices=(16384, 32768))
    a = p.parse_args()
    torch.npu.set_device(0)
    for offset in (96, 1024, 2048):
        scan(a.batch, a.length, offset)
