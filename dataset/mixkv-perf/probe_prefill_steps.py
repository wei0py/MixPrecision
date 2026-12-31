"""Isolate prefill KV and query movement, and one causal BF16 FIA, on shuffled pages."""

import argparse
import json
import statistics
import time
from types import SimpleNamespace

import torch
import torch_npu as npu
from vllm_ascend.attention.mixed_kv import _attention
from vllm_ascend.ops.triton.nd_prefill import _read, _tile_write, _write


def measure(n, old):
    torch.manual_seed(123)
    m = n + old
    count = (m + 1023) // 1024
    full = count * 1024
    scale = torch.rand(1, 4, 256, dtype=torch.bfloat16, device="npu") * 0.04 + 0.01
    inv = scale.reciprocal()
    rows = torch.arange(3, n + 3, device="npu")
    src = (
        torch.randperm(count).npu()[:, None] * 1024 + torch.arange(1024, device="npu")
    ).flatten()[:m]
    dst = src[old:]

    def rand(size, heads):
        return torch.randn(size, heads, 256, device="npu", dtype=torch.bfloat16)

    x = rand(n + 3, 4)
    q = rand(n + 3, 16)
    out = torch.zeros_like(q)
    codes = torch.randint(-128, 128, (full, 1024), device="npu", dtype=torch.int8)
    bf = rand(full, 4).view(-1, 1024)
    restored = rand(m, 4)

    def read():
        _read[(48,)](codes, scale, src, restored, old, 8)

    def write():
        _write[(48,)](
            x, codes, scale, inv, rows, src, restored, old, m, *x.stride()[:2]
        )

    def tiled():
        _tile_write[(48,)](
            x,
            codes,
            scale,
            inv,
            rows,
            src,
            restored,
            old,
            m,
            x.stride(0),
            multibuffer=False,
        )

    original = codes.clone()
    if old:
        read()
    write()
    reference = codes.index_select(0, src).view(-1, 4, 256).bfloat16() * scale
    torch.testing.assert_close(restored, reference, atol=0, rtol=0)
    baseline = codes.clone()
    codes.copy_(original)
    restored[old:].zero_()
    tiled()
    torch.testing.assert_close(baseline, codes, atol=0, rtol=0)
    torch.testing.assert_close(restored, reference, atol=0, rtol=0)
    impl = SimpleNamespace(num_heads=16, num_kv_heads=4, scale=1 / 16)
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu()

    def attend():
        return _attention(impl, q[3:], restored, reference, [n], [m], mask)

    result = attend()

    def bf_write():
        npu.npu_scatter_nd_update_(
            bf, dst[:, None], x.index_select(0, rows).reshape(-1, 1024)
        )

    def bf_read():
        return bf.index_select(0, src)

    ops = {
        "int8_write_restore": write,
        "int8_tiled": tiled,
        "bf16_write": bf_write,
        "query_select": lambda: q.index_select(0, rows),
        "output_index": lambda: out.index_copy_(0, rows, result),
        "output_slice": lambda: out[3:].copy_(result),
        "fia": attend,
    }
    if old:
        ops.update(int8_history=read, bf16_history=bf_read)
    samples = {k: [] for k in ops}
    for j in range(7):
        for name in list(ops) if j % 2 else list(reversed(ops)):
            fn = ops[name]
            iters = 3 if name == "fia" else 20
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.npu.synchronize()
            if j >= 2:
                samples[name].append((time.perf_counter() - start) * 1e6 / iters)
    print(
        "PREFILL",
        json.dumps(
            {
                "query": n,
                "history": old,
                "samples": samples,
                "us": {k: statistics.median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("query", type=int)
    p.add_argument("history", type=int)
    a = p.parse_args()
    if not 0 < a.query <= 16384 or not 0 <= a.history <= 32768:
        p.error("Invalid prefill sizes")
    measure(a.query, a.history)
