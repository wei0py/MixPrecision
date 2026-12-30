"""Single-request causal prefill probe on shuffled INT8 pages, no full KV restore."""

import argparse
import json
import statistics
import time

import torch
import torch_npu as npu
import triton
import triton.language as tl


@triton.jit
def _paged(q, k, v, sk, sv, table, out, prefix, M: tl.constexpr, N: tl.constexpr):
    task = tl.program_id(0)
    h = task % 16
    i = task // 16 * M + tl.arange(0, M)
    d = tl.arange(0, 256)
    col = h // 4 * 256 + d
    off = i[:, None] * 4096 + h * 256 + d[None, :]
    query = tl.load(q + off)
    ks = tl.load(sk + col)
    vs = tl.load(sv + col)
    acc = tl.full((M, 256), 0, tl.float32)
    high = tl.full((M,), -float("inf"), tl.float32)
    total = tl.full((M,), 0, tl.float32)
    for start in range(0, prefix + (task // 16 + 1) * M, N):
        j = start + tl.arange(0, N)
        # Both tile widths divide 320, so all columns use a single page.
        physical = tl.load(table + start // 320) * 320 + start % 320 + tl.arange(0, N)
        loc = physical[:, None] * 1024 + col[None, :]
        key = (tl.load(k + loc).to(tl.bfloat16) * ks[None, :]).to(tl.bfloat16)
        scores = tl.dot(query, tl.trans(key)) * 0.0625
        scores = tl.where(j[None, :] <= prefix + i[:, None], scores, -float("inf"))
        top = tl.maximum(high, tl.max(scores, axis=1))
        prev = tl.exp(high - top)
        w = tl.exp(scores - top[:, None])
        val = (tl.load(v + loc).to(tl.bfloat16) * vs[None, :]).to(tl.bfloat16)
        acc = acc * prev[:, None] + tl.dot(w.to(tl.bfloat16), val)
        total = total * prev + tl.sum(w, axis=1)
        high = top
    tl.store(out + off, (acc / total[:, None]).to(tl.bfloat16))


def run(n, length, tile):
    assert n % 64 == 0 and length % 64 == 0 and length >= n
    pages = (length + 319) // 320
    q = torch.randn(n, 16, 256, dtype=torch.bfloat16, device="npu")
    kv = [
        torch.randint(-64, 64, (pages * 320, 1024), device="npu", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [
        torch.rand(1024, device="npu", dtype=torch.bfloat16) * 0.03 + 0.01 for _ in kv
    ]
    table = torch.randperm(pages, dtype=torch.int32).npu()
    ids = (table[:, None] * 320 + torch.arange(320, device="npu")).flatten()[:length]
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu()
    out = torch.empty_like(q)

    def direct():
        _paged[(n // tile * 16,)](q, *kv, *scales, table, out, length - n, tile, tile)
        return out

    def dense():
        data = [
            (x.index_select(0, ids).bfloat16() * s).view(-1, 4, 256)
            for x, s in zip(kv, scales)
        ]
        return npu.npu_fused_infer_attention_score(
            q,
            *data,
            input_layout="TND",
            actual_seq_lengths=[n],
            actual_seq_lengths_kv=[length],
            atten_mask=mask,
            sparse_mode=3,
            num_heads=16,
            num_key_value_heads=4,
            scale=1 / 16,
        )[0].view_as(q)

    ref = dense().cpu().float()
    got = direct().cpu().float()
    err = ((ref - got).norm() / ref.norm()).item()
    print("L2", err, flush=True)
    torch.testing.assert_close(got, ref, atol=0.03, rtol=0.04)
    assert err < 0.02
    samples = {"dense": [], "direct": []}
    for r in range(5):
        for name, fn in [("dense", dense), ("direct", direct)][:: 1 if r % 2 else -1]:
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                fn()
            torch.npu.synchronize()
            if r:
                samples[name].append((time.perf_counter() - start) * 200)
    print(
        "BENCH",
        json.dumps(
            {
                "tile": tile,
                "query": n,
                "length": length,
                "l2": err,
                "ms": {k: statistics.median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", type=int, choices=(16, 32), default=32)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(55)
    for n, length in [(128, 512), (512, 16384), (512, 32768)]:
        run(n, length, args.tile)
