"""Replay single-page attention after changing query, KV values, slots and lengths."""

import json
import statistics
import time

import torch
import torch_npu  # noqa: F401
from vllm_ascend.ops.triton.nd_short_attention import attention_short


def run():
    torch.npu.set_device(0)
    torch.manual_seed(56)
    n = 16
    full = [
        torch.randn(n * 640, 1024, device="npu", dtype=torch.bfloat16) for _ in range(2)
    ]
    low = [
        torch.randint(-64, 64, x.shape, dtype=torch.int8, device="npu") for x in full
    ]
    scales = [
        torch.full((1024,), s, device="npu", dtype=torch.bfloat16)
        for s in (0.03125, 0.0625)
    ]
    inv = [s.reciprocal() for s in scales]
    q = torch.randn(n, 16, 256, device="npu", dtype=torch.bfloat16)
    current = [torch.randn(n, 4, 256, device="npu", dtype=torch.bfloat16) for _ in full]

    def plan(length):
        return torch.tensor(
            [
                [
                    int(i % 4 != 0),
                    i * 640 + length - 1,
                    i * 640,
                    i * 640,
                    (i + 1) * length,
                ]
                for i in range(n)
            ],
            device="npu",
        )

    desc = plan(320)

    def eager():
        return attention_short(q, *current, full, low, inv, scales, desc)

    for _ in range(3):
        eager()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = eager()
    for length in (321, 337, 383):
        desc.copy_(plan(length))
        for x in [q, *current]:
            x.normal_()
        copies = [x.clone() for x in full + low]
        ref = attention_short(q, *current, copies[:2], copies[2:], inv, scales, desc)
        graph.replay()
        for x, y in zip([out, *full, *low], [ref, *copies]):
            torch.testing.assert_close(x.cpu(), y.cpu(), atol=0, rtol=0)
    samples = {"eager": [], "graph": []}
    for i in range(6):
        for name, fn in [("graph", graph.replay), ("eager", eager)][
            :: 1 if i % 2 else -1
        ]:
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(50):
                fn()
            torch.npu.synchronize()
            if i:
                samples[name].append((time.perf_counter() - start) * 2e4)
    print("BENCH", json.dumps({k: statistics.median(v) for k, v in samples.items()}))


if __name__ == "__main__":
    run()
