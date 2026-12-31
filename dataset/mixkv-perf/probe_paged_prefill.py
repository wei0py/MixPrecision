"""Single and ragged causal prefill probe on shuffled INT8 pages, no full KV restore."""

import argparse
import json
import statistics
import time

import torch
import torch_npu as npu
import triton
import triton.language as tl


@triton.jit
def _paged(
    q,
    k,
    v,
    sk,
    sv,
    table,
    out,
    prefix,
    n,
    descriptors,
    M: tl.constexpr,
    N: tl.constexpr,
    PAGE: tl.constexpr,
):
    task = tl.program_id(0)
    h = task % 16
    start_row = task // 16 * M
    q_offset = 0
    page_offset = 0
    if descriptors is not None:
        desc = descriptors + task // 16 * 5
        q_offset = tl.load(desc)
        page_offset = tl.load(desc + 1)
        start_row = tl.load(desc + 2)
        n = tl.load(desc + 3)
        prefix = tl.load(desc + 4)
    i = start_row + tl.arange(0, M)
    d = tl.arange(0, 256)
    col = h // 4 * 256 + d
    off = (q_offset + i)[:, None] * 4096 + h * 256 + d[None, :]
    query = tl.load(q + off, (i < n)[:, None], other=0)
    ks = tl.load(sk + col)
    vs = tl.load(sv + col)
    acc = tl.full((M, 256), 0, tl.float32)
    high = tl.full((M,), -float("inf"), tl.float32)
    total = tl.full((M,), 0, tl.float32)
    for start in range(0, prefix + tl.minimum(n, start_row + M), N):
        j = start + tl.arange(0, N)
        # The key tile divides the page width. The final physical page is padded.
        physical = (
            tl.load(table + page_offset + start // PAGE) * PAGE
            + start % PAGE
            + tl.arange(0, N)
        )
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
    tl.store(out + off, (acc / total[:, None]).to(tl.bfloat16), (i < n)[:, None])


def plan(chunks, page, tile):
    rows = []
    queries, lengths = [], []
    q_offset = page_offset = kv_offset = 0
    for count, length in chunks:
        if count < 1 or count > length:
            raise ValueError("Invalid query or KV length")
        rows.extend(
            (q_offset, page_offset, start, count, length - count)
            for start in range(0, count, tile)
        )
        q_offset += count
        kv_offset += length
        page_offset += (length + page - 1) // page
        queries.append(q_offset)
        lengths.append(kv_offset)
    return rows, queries, lengths, page_offset


def run(chunks, tile, key_tile, page, repeats):
    assert page % key_tile == 0
    rows, queries, lengths, pages = plan(chunks, page, tile)
    n, length = queries[-1], lengths[-1]
    descriptors = (
        torch.tensor(rows, dtype=torch.int32).npu() if len(chunks) > 1 else None
    )
    q = torch.randn(n, 16, 256, dtype=torch.bfloat16, device="npu")
    kv = [
        torch.randint(-64, 64, (pages * page, 1024), device="npu", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [
        torch.rand(1024, device="npu", dtype=torch.bfloat16) * 0.03 + 0.01 for _ in kv
    ]
    table = torch.randperm(pages, dtype=torch.int32).npu()
    positions = table[:, None] * page + torch.arange(page, device="npu")
    ids = []
    first = 0
    for _, size in chunks:
        stop = first + (size + page - 1) // page
        ids.append(positions[first:stop].flatten()[:size])
        first = stop
    ids = torch.cat(ids)
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu()
    out = torch.empty_like(q)

    def direct():
        _paged[(len(rows) * 16,)](
            q,
            *kv,
            *scales,
            table,
            out,
            length - n,
            n,
            descriptors,
            tile,
            key_tile,
            page,
        )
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
            actual_seq_lengths=queries,
            actual_seq_lengths_kv=lengths,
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
    per_request = []
    begin = 0
    for end in queries:
        a, b = ref[begin:end], got[begin:end]
        per_request.append(((a - b).norm() / a.norm()).item())
        begin = end
    assert max(per_request) < 0.02
    samples = {"dense": [], "direct": []}
    for r in range(5):
        for name, fn in [("dense", dense), ("direct", direct)][:: 1 if r % 2 else -1]:
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(repeats):
                fn()
            torch.npu.synchronize()
            if r:
                samples[name].append((time.perf_counter() - start) * 1000 / repeats)
    print(
        "BENCH",
        json.dumps(
            {
                "tile": tile,
                "chunks": chunks,
                "per_request_l2": per_request,
                "key_tile": key_tile,
                "page": page,
                "repeats": repeats,
                "samples": samples,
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
    parser.add_argument("--tile", type=int, choices=(16, 32, 64), default=32)
    parser.add_argument("--key-tile", type=int, choices=(16, 32, 64))
    parser.add_argument("--page", type=int, choices=(320, 640), default=320)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--long", action="store_true")
    group.add_argument("--ragged", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(55)
    cases = [(128, 512), (512, 16384), (512, 32768)]
    if args.long:
        cases = [(127, 641), (511, 16383), (8192, 16384), (16384, 32768)]
    batches = [[case] for case in cases]
    if args.ragged:
        batches = [
            [(7, 641), (33, 129), (1, 1), (86, 86)],
            [(8185, 16384), (7, 7)],
            [(16369, 32768), (15, 15)],
        ]
    for chunks in batches:
        repeats = 1 if sum(q for q, _ in chunks) >= 8192 else 5
        run(chunks, args.tile, args.key_tile or args.tile, args.page, repeats)
