"""Isolate INT8 history restore and single-token paged attention on 910B1."""

import json
from statistics import median

import torch
import torch_npu
from probe_decode_fia import bench
from vllm_ascend.attention.paged_c8 import decode_paged_c8
from vllm_ascend.ops.triton.nd_prefill import _read


def measure(n, batch=12):
    torch.manual_seed(110)
    opts = {"dtype": torch.bfloat16, "device": "npu"}
    q = torch.randn(batch, 16, 256, **opts)
    planes = [
        torch.randint(-100, 100, (batch * n, 1024), device="npu", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [torch.rand(1, 4, 256, **opts) * 0.02 + 0.01 for _ in planes]
    table = torch.randperm(batch * n // 128, dtype=torch.int32).view(batch, -1).npu()
    slots = (
        table.flatten().long()[:, None] * 128 + torch.arange(128, device="npu")
    ).flatten()
    out = [torch.empty(batch * n, 4, 256, **opts) for _ in planes]
    linear = torch.arange(table.numel(), device="npu", dtype=torch.int32).view_as(table)
    lens = [n - i for i in range(batch)]

    def restore(tile=8, count=batch * n):
        for x, s, y in zip(planes, scales, out):
            _read[(48,)](x, s, slots, y, count, tile)

    def fused():
        return decode_paged_c8(
            q,
            *(x.view(-1, 128, 1024) for x in planes),
            *(s.unsqueeze(2) for s in scales),
            table,
            lens,
            num_heads=16,
            num_kv_heads=4,
            block_size=128,
            softmax_scale=1 / 16,
        )

    def materialized():
        return torch_npu.npu_fused_infer_attention_score(
            q,
            *(x.view(-1, 128, 1024) for x in out),
            input_layout="TND",
            block_table=linear,
            block_size=128,
            actual_seq_lengths=list(range(1, batch + 1)),
            actual_seq_lengths_kv=lens,
            num_heads=16,
            num_key_value_heads=4,
            scale=1 / 16,
            sparse_mode=0,
        )[0].reshape_as(q)

    def separate():
        restore()
        return materialized()

    expected = separate().clone()
    actual = fused()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
    error = (actual.float() - expected.float()).abs().max().item()
    ops = {"fia_int8": fused, "restore_fia": separate, "fia_bf16": materialized}
    for tile in (4, 8, 16):
        for y in out:
            y[:n].zero_()
        restore(tile, n)
        for x, s, y in zip(planes, scales, out):
            ref = x.index_select(0, slots[:n]).view(n, 4, 256).bfloat16() * s
            torch.testing.assert_close(y[:n], ref, atol=0, rtol=0)
        ops[f"read_{tile}"] = lambda tile=tile: restore(tile, n)
    times = bench(ops, repeats=10)
    print(
        "KVREAD",
        json.dumps(
            {
                "n": n,
                "batch": batch,
                "max_error": error,
                "us": {k: median(v) for k, v in times.items()},
                "samples": times,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.npu.set_device(0)
    for length in (8192, 16384, 32768):
        measure(length)
