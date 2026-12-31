"""Measure one K or V plane. Exclude attention and metadata construction."""

import argparse
import json
import statistics
import time

import torch
import torch_npu as npu
from vllm_ascend.ops.triton.nd_prefill import prepare_prefill


def measure(n, m):
    torch.manual_seed(42)
    x = torch.randn(n, 4, 256, dtype=torch.bfloat16, device="npu")
    c = torch.randint(-125, 125, (m + 128, 1024), dtype=torch.int8, device="npu")
    d = c.clone()
    s = torch.rand(1, 4, 256, dtype=torch.bfloat16, device="npu") * 0.04 + 0.01
    i = s.reciprocal()
    r = torch.arange(n, device="npu")
    a = torch.randperm((m + 127) // 128, dtype=torch.int64).npu()
    src = (a[:, None] * 128 + torch.arange(128, device="npu")).flatten()[:m]
    dst = src[m - n :]
    if m == n:
        src = None

    def base():
        h = (x.index_select(0, r) * i).round().clamp(-128, 127).to(torch.int8)
        npu.npu_scatter_nd_update_(c, dst[:, None], h.reshape(-1, 1024))
        if src is not None:
            h = c.index_select(0, src).view(-1, 4, 256)
        return h.bfloat16() * s

    def fast():
        return prepare_prefill(x, d, s, i, r, dst, src)

    ref = base()
    got = fast()
    torch.testing.assert_close(c, d, atol=0, rtol=0)
    torch.testing.assert_close(ref, got, atol=0, rtol=0)
    samples = [[], []]
    for j in range(7):
        for k in [j % 2, 1 - j % 2]:
            fn = (base, fast)[k]
            torch.npu.synchronize()
            t = time.perf_counter()
            for _ in range(20):
                fn()
            torch.npu.synchronize()
            if j >= 2:
                samples[k].append((time.perf_counter() - t) * 5e4)
    print(
        json.dumps(
            dict(
                query=n,
                kv=m,
                base=samples[0],
                fast=samples[1],
                us=list(map(statistics.median, samples)),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=int)
    parser.add_argument("kv", type=int)
    args = parser.parse_args()
    if not 0 < args.query <= args.kv:
        parser.error("Require 0 < query <= kv")
    measure(args.query, args.kv)
