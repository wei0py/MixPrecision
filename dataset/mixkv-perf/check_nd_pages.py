"""Exercise page boundaries and compare BF16 TND outputs across physical tilings."""

import argparse
import json
from types import SimpleNamespace as NS

import torch
import torch_npu as npu
from vllm_ascend.attention.experimental_nd import groups
from vllm_ascend.ops.triton.packed_replay_map import refresh, row_order


def verify_map(length, block, tile, capture=False):
    rows = 16
    cap = length // block + 4
    logical = torch.randperm(rows * cap).view(rows, cap) + 1
    addresses = torch.randperm(2 * (rows * cap + 1)).view(-1, 2)
    formats = {i: ("bf16" if i % 4 == 0 else "int8", False) for i in range(rows)}
    step = NS(
        request_ids=list(formats),
        formats=formats,
        packed=NS(
            addresses=addresses.npu(),
            kernel_block_size=128,
            logical_block_size=block,
            c8_tile=tile,
        ),
    )
    ratio = block // 128
    attn = NS(
        block_tables=(logical[..., None] * ratio + torch.arange(ratio))
        .flatten(1)
        .int()
        .npu()
    )
    plans = None
    for delta in (
        -1,
        0,
        1,
        127,
        128,
        255,
        256,
        319,
        320,
        511,
        512,
        639,
        640,
        1023,
        1024,
        2047,
    ):
        if capture:
            logical = logical.roll(1, dims=0)
            addresses = addresses.roll(1, dims=0)
            step.packed.addresses.copy_(addresses)
            attn.block_tables.copy_(
                (logical[..., None] * ratio + torch.arange(ratio)).flatten(1).int()
            )
        lens = [length + delta - i for i in range(rows)]
        attn.seq_lens_list = lens
        attn.slot_mapping = torch.tensor(
            [
                int(logical[i, (n - 1) // block]) * block + (n - 1) % block
                for i, n in enumerate(lens)
            ],
            device="npu",
        )
        reference = list(groups(step, attn, block, 0))
        if plans is None:
            plans = list(groups(step, attn, block, 0))
            order = row_order(step, plans)
            idx = {
                low: torch.tensor(keys, dtype=torch.int32, device="npu")
                for low, keys in order.items()
            }
            if capture:
                fixed = NS(
                    block_tables=attn.block_tables.clone(),
                    slot_mapping=attn.slot_mapping.clone(),
                    seq_lens_list=lens,
                )
                sizes = torch.tensor(lens, dtype=torch.int32, device="npu")
                refresh(step, fixed, plans, order, idx, sizes=sizes)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    refresh(step, fixed, plans, order, idx, sizes=sizes)
        if capture:
            fixed.block_tables.copy_(attn.block_tables)
            fixed.slot_mapping.copy_(attn.slot_mapping)
            sizes.copy_(torch.tensor(lens, dtype=torch.int32))
            graph.replay()
            lengths = {low: [lens[i] for i in rows_] for low, rows_ in order.items()}
        else:
            lengths = refresh(step, attn, plans, order, idx)
        for new, old in zip(plans, reference, strict=True):
            low = new[0]
            if lengths[low] != old[4]:
                raise ValueError("Stale sequence lengths")
            for j in (2, 3):
                torch.testing.assert_close(new[j], old[j], rtol=0, atol=0)
            width = tile if low else block // 2
            for req, slot, table in zip(
                order[low], new[2].tolist(), new[3].tolist(), strict=True
            ):
                pos = lens[req] - 1
                page = logical[req, pos // block]
                unit = int(addresses[page, 0 if low else (pos % block) // width])
                expected = unit * (block if low else width) + pos % (
                    block if low else width
                )
                if (
                    expected != slot
                    or table[pos // width] * width + pos % width != expected
                ):
                    raise ValueError("Cross-page write and read disagree")
    return rows * 16


def verify_bf(length, b):
    padded = ((length + 2048 + 2559) // 2560) * 2560
    q = torch.randn(b, 16, 256, device="npu", dtype=torch.bfloat16)
    cache = [
        torch.randn(b * padded, 1024, device="npu", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    pages = torch.randperm(b * padded // 2560, dtype=torch.int32).view(b, -1)
    outputs = {}
    for tile in (320, 512):
        parts = 2560 // tile
        table = (
            (pages[..., None] * parts + torch.arange(parts, dtype=torch.int32))
            .flatten(1)
            .npu()
        )
        outputs[tile] = []
        for offset in (96, 1024, 2048):
            y = npu.npu_fused_infer_attention_score(
                q,
                *(x.view(-1, tile, 1024) for x in cache),
                block_size=tile,
                block_table=table,
                actual_seq_lengths=list(range(1, b + 1)),
                actual_seq_lengths_kv=[length + offset - i * 2 for i in range(b)],
                input_layout="TND",
                num_heads=16,
                num_key_value_heads=4,
                scale=1 / 16,
                sparse_mode=0,
            )[0]
            outputs[tile].append(y)
    return [
        int((a != b).sum().item())
        for a, b in zip(outputs[320], outputs[512], strict=True)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("length", type=int, choices=(16384, 32768))
    p.add_argument("--capture-map", action="store_true")
    args = p.parse_args()
    n = args.length
    torch.npu.set_device(0)
    torch.manual_seed(132)
    maps = sum(
        verify_map(n, block, tile, args.capture_map)
        for block, tile in ((640, 128), (1024, 128), (1024, 256), (1024, 512))
    )
    errors = {b: verify_bf(n, b) for b in (2, 4, 6, 8, 10, 16, 20, 24, 32)}
    print(
        "PAGES",
        json.dumps(
            {
                "length": n,
                "capture_map": args.capture_map,
                "rows": maps,
                "bf_different": errors,
            }
        ),
        flush=True,
    )
