"""Paired task checks on the same isolated engine as the throughput test."""

import json
import random
import sys
import time

from capacity_order import generate_ordered, rotate_prompts
from run_budget import precision, prompts_for


def chat_ids(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def extended_ids(tokenizer, text, n, background):
    """Keep the task at the end of one exact-length chat turn."""
    marker = "<BACKGROUND_LOG>"
    msg = (
        "Unrelated archive (ignore for the task):\n"
        + marker
        + "\nEnd of archive.\n\n"
        + text
    )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    left, right = [
        tokenizer.encode(part, add_special_tokens=False)
        for part in rendered.split(marker)
    ]
    room = n - len(left) - len(right)
    if not 0 < room <= len(background):
        raise ValueError("Cannot fit complete task and archive in the context")
    return left + background[:room] + right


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


def protect_schema(row, allow_readonly):
    tools = row.get("tools")
    if not tools:
        return False
    return not allow_readonly or not all(
        isinstance(schema, dict)
        and isinstance(schema.get("annotations"), dict)
        and schema["annotations"].get("readOnlyHint") is True
        for schema in tools
    )


def quality_modes(
    items,
    batch,
    protect_tools,
    protect_order=False,
    allow_readonly=False,
    bf16_requests=None,
):
    """Route only from tool declarations before generation, without scoring data."""
    if protect_tools:
        return [
            "bf16"
            if protect_schema(row, allow_readonly)
            or (protect_order and row.get("requires_event_order"))
            else "int8"
            for row, _ in items
        ]
    return [precision(i, batch, bf16_requests=bf16_requests) for i in range(len(items))]


def evaluate(engine, a, pool):
    from vllm import SamplingParams

    sys.path.insert(0, str(a.quality.resolve()))
    from score import score_item

    tok = engine.get_tokenizer()

    def run(path, prompts, warm=False, modes=None, timing=None):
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
                a.prefill_span,
                a.prefill_tile,
                a.fresh_kv,
                a.bf16_requests,
                a.paired_kv,
            ),
        )
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=4 if warm else 256,
                ignore_eos=warm,
                extra_args={
                    "kv_cache_precision": "bf16" if path == "bf16" else modes[i]
                },
            )
            for i in range(len(prompts))
        ]
        start = time.perf_counter()
        out = generate_ordered(engine, prompts, params, a.balance_order)
        elapsed = time.perf_counter() - start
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
        if a.fresh_kv:
            expected = path == "fused" and "int8" in modes
            if bool(stats["fresh_rows"]) != expected:
                raise RuntimeError("Unexpected fresh KV coverage")
        if timing is not None:
            from run_budget import metrics

            timing["seconds"] += elapsed
            timing["capture"] += stats["capture"] + stats["tail_capture"]
            timing["replay"] += stats["replay"]
            timing["preemptions"] += metrics(out)["preemptions"]
            timing["ids"].extend(tuple(o.outputs[0].token_ids) for o in out)
        return [o.outputs[0].text for o in out], stats["replay"]

    run("bf16", prompts_for(pool, a.length, a.batch), True)
    (peak,) = (
        engine.collective_rpc("calibration_peak") if a.compact_static_nd else (None,)
    )
    background = None
    if a.long_quality:
        archive = "".join(
            f"Station {i:04d}: temperature {12 + i % 19} degrees, wind {i % 17} km/h.\n"
            for i in range(4096)
        )
        background = tok.encode(archive, add_special_tokens=False)
    cases = []
    if a.transfer_suite:
        from transfer_quality import cases as transfer_cases

        records = transfer_cases(
            289 if a.short_events else 286,
            short_events=a.short_events,
            single_gate=a.single_gate,
        )
    elif a.quality_holdout:
        from holdout_quality import cases as held_out

        records = held_out(a.holdout_seed)
    else:
        records = (
            json.loads(line)
            for name in (
                "ruler-niah",
                "longbench-offline",
                "bfcl-offline",
                "tau2-retail-offline",
            )
            for line in (a.quality / f"{name}.jsonl").read_text().splitlines()
        )
    for row in records:
        if row.get("sandbox"):
            raise ValueError("Offline tasks only")
        text = row["prompt"]
        ids = (
            chat_ids(tok, text)
            if background is None
            else extended_ids(tok, text, a.length, background)
        )
        cases.append((row, ids))
    if len(cases) != 28:
        raise ValueError("Expected the 28-task offline suite")
    if a.quality_steady:
        return measure_tasks(a, cases, run, score_item, peak)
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
            padded = rotate_prompts(padded, a.prompt_shift)
            prompts = [{"prompt_token_ids": ids} for _, ids in padded]
            modes = quality_modes(
                padded,
                a.batch,
                a.protect_tools and kind == "offline",
                a.protect_order,
                bf16_requests=a.bf16_requests,
            )
            outputs = {}
            for path in (
                ("bf16", "fused") if start % (2 * a.batch) == 0 else ("fused", "bf16")
            ):
                outputs[path], count = run(path, prompts, modes=modes)
                replays[path] += count
            for i, (row, _) in enumerate(group):
                position = (i - a.prompt_shift) % a.batch
                base, new = outputs["bf16"][position], outputs["fused"][position]
                results.append(
                    {
                        "benchmark": row["benchmark"],
                        "id": row["id"],
                        "precision": modes[position],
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
                    "prefill_span": a.prefill_span,
                    "prefill_tile": a.prefill_tile,
                    "fresh_kv": a.fresh_kv,
                    "bf16_requests": a.bf16_requests,
                    "paired_kv": a.paired_kv,
                    "prompt_shift": a.prompt_shift,
                    "async_nd": a.async_nd,
                    "align_prefill": a.align_prefill,
                    "chunk": a.chunk if a.chunk is not None else a.length // 2,
                    "unpad_gdn": a.unpad_gdn,
                    "min_steps": a.min_steps,
                    "kind": kind,
                    "long_quality": a.long_quality,
                    "protect_tools": a.protect_tools,
                    "quality_holdout": a.quality_holdout,
                    "protect_order": a.protect_order,
                    "holdout_seed": a.holdout_seed if a.quality_holdout else None,
                    "calibration_peak": peak,
                    "prompt_range": [
                        min(len(ids) for _, ids in items),
                        max(len(ids) for _, ids in items),
                    ],
                    "replay": replays,
                    "tasks": results,
                }
            ),
            flush=True,
        )


def measure_tasks(a, cases, run, score_item, peak):
    """Time complete unpadded suites. Score outside the generation interval."""
    if len({row["id"] for row, _ in cases}) != 28 or any(
        len(ids) != a.length for _, ids in cases
    ):
        raise ValueError("Expected 28 distinct exact-length tasks")
    modes = quality_modes(cases, a.batch, True, a.protect_order, a.allow_readonly_int8)
    paths = ("bf16", "fused")
    stable = {path: [] for path in paths}
    reference = {}
    scores = {}
    for turn in range(6):
        for path in (
            paths if (turn + a.batch // 8 + a.length // 16384) % 2 == 0 else paths[::-1]
        ):
            timing = {
                "seconds": 0.0,
                "capture": 0,
                "replay": 0,
                "preemptions": 0,
                "ids": [],
            }
            outputs = []
            for start in range(0, len(cases), a.batch):
                prompts = [
                    {"prompt_token_ids": ids}
                    for _, ids in cases[start : start + a.batch]
                ]
                text, _ = run(
                    path, prompts, modes=modes[start : start + a.batch], timing=timing
                )
                outputs.extend(text)
            if turn < 3:
                continue
            ids = timing.pop("ids")
            if (
                len(ids) != len(cases)
                or not all(ids)
                or timing["capture"]
                or timing["preemptions"]
            ):
                raise RuntimeError("Incomplete or unstable task generation")
            if path in reference and (
                ids != reference[path] or timing["replay"] != stable[path][0]["replay"]
            ):
                raise RuntimeError("Unstable task output or graph coverage")
            reference[path] = ids
            scores[path] = [
                score_item(row, text)["ok"]
                for (row, _), text in zip(cases, outputs, strict=True)
            ]
            stable[path].append(timing)
    tasks = [
        {
            "benchmark": row["benchmark"],
            "precision": modes[i],
            "bf16": scores["bf16"][i],
            "fused": scores["fused"][i],
            "exact": reference["bf16"][i] == reference["fused"][i],
        }
        for i, (row, _) in enumerate(cases)
    ]
    report = {
        k: getattr(a, k)
        for k in (
            "length",
            "batch",
            "resident",
            "min_steps",
            "mib",
            "tokens",
            "nd_tile",
            "capture_map",
            "async_nd",
            "direct_fia",
            "prefill_span",
            "prefill_tile",
            "fresh_kv",
            "paired_kv",
            "align_prefill",
            "protect_tools",
            "quality_holdout",
            "transfer_suite",
            "short_events",
            "single_gate",
            "allow_readonly_int8",
            "protect_order",
            "long_quality",
            "unpad_gdn",
            "compact_static_nd",
            "reserve_generation",
        )
    }
    report.update(
        chunk=a.chunk or a.length // 2,
        calibration_peak=peak,
        steady=stable,
        holdout_seed=a.holdout_seed if a.quality_holdout else None,
        prompt_range=[
            min(len(ids) for _, ids in cases),
            max(len(ids) for _, ids in cases),
        ],
        counts={k: sum(map(len, v)) for k, v in reference.items()},
        tasks=tasks,
    )
    print("TASK_TIME", json.dumps(report, allow_nan=False), flush=True)
