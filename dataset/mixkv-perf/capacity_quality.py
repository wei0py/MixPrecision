"""Paired task checks on the same isolated engine as the throughput test."""

import json
import random
import sys

from capacity_order import generate_ordered
from run_budget import precision, prompts_for


def chat_ids(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def needle(tokenizer, n, index):
    """One exact-length retrieval prompt at one of eight deterministic depths."""
    rng = random.Random(1234 + n + index)
    value = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=8))
    msg = "Find the tracking code in this log.\n<INSERT>\nReply with only the tracking code."
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False)

    left, right = map(enc, text.split("<INSERT>"))
    target = enc(f"\nThe secret tracking code is {value}.\n")
    remain = n - len(left) - len(right) - len(target)
    pos = remain * (2 * (index % 8) + 1) // 16
    filler = enc("Ticket closed. The warehouse scan matched the packing list.\n")
    body = (filler * (remain // len(filler) + 1))[:remain]
    ids = left + body[:pos] + target + body[pos:] + right
    if len(ids) != n:
        raise ValueError("Invalid retrieval length")
    return {
        "id": f"needle-{index}",
        "score": "exact",
        "expected": value,
        "benchmark": "needle",
    }, ids


def evaluate(engine, a, pool):
    from vllm import SamplingParams

    sys.path.insert(0, str(a.quality.resolve()))
    from score import score_item

    tok = engine.get_tokenizer()

    def run(path, prompts, warm=False):
        engine.collective_rpc(
            "select_capacity",
            args=(
                path,
                a.batch,
                False,
                a.resident,
                a.min_steps,
                a.capture_map,
                a.direct_fia,
            ),
        )
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=4 if warm else 256,
                ignore_eos=warm,
                extra_args={
                    "kv_cache_precision": "bf16"
                    if path == "bf16"
                    else precision(i, a.batch)
                },
            )
            for i in range(len(prompts))
        ]
        out = generate_ordered(engine, prompts, params, a.balance_order)
        (stats,) = engine.collective_rpc("capacity_stats")
        if stats["address_rows"] - 1 - stats["physical_units"] != 96 * a.state_ids:
            raise RuntimeError("Unexpected GDN ID capacity")
        if a.nd_tile and (stats["logical_block"], stats["actual_tile"]) != (
            1024,
            a.nd_tile,
        ):
            raise RuntimeError("Requested ND layout not active")
        if len(out) != len(prompts) or not all(o.finished for o in out):
            raise RuntimeError("Incomplete quality batch")
        return [o.outputs[0].text for o in out], stats["replay"]

    run("bf16", prompts_for(pool, a.length, a.batch), True)
    cases = []
    for name in (
        "ruler-niah",
        "longbench-offline",
        "bfcl-offline",
        "tau2-retail-offline",
    ):
        for line in (a.quality / f"{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("sandbox"):
                raise ValueError("Offline tasks only")
            cases.append((row, chat_ids(tok, row["prompt"])))
    if len(cases) != 28:
        raise ValueError("Expected the 28-task offline suite")
    for kind, items in (
        ("offline", cases),
        ("retrieval", [needle(tok, a.length, i) for i in range(max(a.batch, 24))]),
    ):
        results = []
        replays = {"bf16": 0, "fused": 0}
        for start in range(0, len(items), a.batch):
            group = items[start : start + a.batch]
            # Pad only the final partial batch. Exclude padding when scoring.
            padded = group + items[: a.batch - len(group)]
            prompts = [{"prompt_token_ids": ids} for _, ids in padded]
            outputs = {}
            for path in (
                ("bf16", "fused") if start % (2 * a.batch) == 0 else ("fused", "bf16")
            ):
                outputs[path], count = run(path, prompts)
                replays[path] += count
            for i, (row, _) in enumerate(group):
                base, new = outputs["bf16"][i], outputs["fused"][i]
                results.append(
                    {
                        "benchmark": row["benchmark"],
                        "id": row["id"],
                        "precision": precision(i, a.batch),
                        "bf16": score_item(row, base)["ok"],
                        "fused": score_item(row, new)["ok"],
                        "exact": base == new,
                    }
                )
        print(
            "QUALITY",
            json.dumps(
                {
                    "length": a.length,
                    "batch": a.batch,
                    "reserve_generation": a.reserve_generation,
                    "compact_static_nd": a.compact_static_nd,
                    "resident": a.resident,
                    "nd_tile": a.nd_tile,
                    "balance_order": a.balance_order,
                    "state_ids": a.state_ids,
                    "weight_nz": a.weight_nz,
                    "capture_map": a.capture_map,
                    "direct_fia": a.direct_fia,
                    "async_nd": a.async_nd,
                    "unpad_gdn": a.unpad_gdn,
                    "min_steps": a.min_steps,
                    "kind": kind,
                    "replay": replays,
                    "tasks": results,
                }
            ),
            flush=True,
        )
