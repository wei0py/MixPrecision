"""Single-layer Qwen3.5-4B decode probes on synthetic paged KV, TP1."""

import argparse
import json
import statistics
import time

import torch
import torch_npu as npu


def bench(ops, repeats=20):
    samples = {k: [] for k in ops}
    for i in range(6):
        for name, fn in list(ops.items())[:: 1 if i % 2 else -1]:
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(repeats):
                fn()
            torch.npu.synchronize()
            if i:
                samples[name].append((time.perf_counter() - start) * 1e6 / repeats)
    return samples


def main(b, n, sweep=False):
    torch.npu.set_device(0)
    torch.manual_seed(75)
    opts = {"device": "npu", "dtype": torch.bfloat16}
    q = torch.randn(b, 16, 256, **opts)
    split = b // 4
    scale = torch.full((1, 4, 1, 256), 1 / 32, **opts)
    blocks = (n + 639) // 640
    size = b * blocks * 640
    low = [
        torch.randint(-64, 64, (size, 1024), device="npu", dtype=torch.int8)
        for _ in range(2)
    ]
    high = [x.bfloat16() / 32 for x in low]
    pages = torch.randperm(b * blocks, dtype=torch.int32).view(b, -1)
    tables = {
        tile: (
            pages[..., None] * (640 // tile)
            + torch.arange(640 // tile, dtype=torch.int32)
        )
        .flatten(1)
        .npu()
        for tile in (128, 320)
    }

    def fia(start, end, c8, tile):
        args = {
            "input_layout": "TND",
            "actual_seq_lengths": list(range(1, end - start + 1)),
        }
        x = q[start:end]
        if c8:
            x = x.unsqueeze(2)
            args = {
                "input_layout": "BNSD",
                "key_antiquant_scale": scale,
                "value_antiquant_scale": scale,
                "antiquant_mode": 0,
                "key_antiquant_mode": 0,
                "value_antiquant_mode": 0,
                "inner_precise": 1,
            }
        return npu.npu_fused_infer_attention_score(
            x,
            *(k.view(-1, tile, 1024) for k in (low if c8 else high)),
            block_table=tables[tile][start:end],
            block_size=tile,
            actual_seq_lengths_kv=[n] * (end - start),
            num_heads=16,
            num_key_value_heads=4,
            scale=1 / 16,
            sparse_mode=0,
            **args,
        )[0].reshape(-1, 16, 256)

    ref = fia(0, b, False, 320).float()

    def run(cut, c8, tile):
        out = torch.empty_like(q)
        if cut:
            out[:cut].copy_(fia(0, cut, False, 320))
        out[cut:].copy_(fia(cut, b, c8, tile))
        return out

    graphs = {}
    errors = {}
    if sweep:

        def chunks(start, stop, c8, w):
            out = torch.empty_like(q[start:stop])
            for i in range(start, stop, w):
                end = min(i + w, stop)
                out[i - start : end - start].copy_(fia(i, end, c8, 128 if c8 else 320))
            return out

        for name, start, stop, c8 in [
            ("lo", split, b, True),
            ("hi", 0, split, False),
            ("bf", 0, b, False),
        ]:
            for w in range(1, stop - start + 1):
                if (stop - start + w - 1) // w > 5:
                    continue
                chunks(start, stop, c8, w)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    y = chunks(start, stop, c8, w)
                g.replay()
                key = name + str(w)
                errors[key] = float(
                    (y.float() - ref[start:stop]).norm() / ref[start:stop].norm()
                )
                assert errors[key] < 0.03, errors
                graphs[key] = (g, y)
        samples = bench({k: g.replay for k, (g, y) in graphs.items()}, repeats=8)
    else:
        for name, params in {
            "bf": (0, False, 320),
            "split_bf": (split, False, 320),
            "split_bf128": (split, False, 128),
            "mixed": (split, True, 128),
            "int8": (0, True, 128),
            "bf128": (0, False, 128),
        }.items():
            run(*params)
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                y = run(*params)
            g.replay()
            errors[name] = float((y.float() - ref).norm() / ref.norm())
            assert errors[name] < 0.03, errors
            graphs[name] = (g, y)
        # Standalone one-plane read and materialization. These are not FIA subkernel timings.
        idx = pages.flatten().long().npu()
        data = low[0].view(-1, 640, 1024)
        ops = {k: g.replay for k, (g, y) in graphs.items()}
        ops.update(
            read=lambda: data.index_select(0, idx),
            restore=lambda: data.index_select(0, idx).bfloat16() * scale.view(1024),
        )
        samples = bench(ops)
    print(
        "PROBE",
        json.dumps(
            {
                "batch": b,
                "length": n,
                "l2": errors,
                "us": {k: statistics.median(v) for k, v in samples.items()},
                "samples": samples,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=int, choices=(8, 16, 24, 32))
    parser.add_argument("length", type=int, choices=(16384, 32768))
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Vary FIA group widths with up to five calls per group",
    )
    parser.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        choices=(0, 256, 512, 1024),
        default=[0],
        help="Extra cached tokens for a fixed-length decode step",
    )
    a = parser.parse_args()
    for offset in a.offsets:
        main(a.batch, a.length + offset, a.sweep)
