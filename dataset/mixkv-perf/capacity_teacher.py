"""Offline-only greedy agreement at identical BF16 prefixes. Never used for timing."""

import hashlib
import json

from capacity_order import generate_ordered, rotate_prompts
from run_budget import precision, prompts_for


def install(runner, prompts, targets, *, check_schedule=False):
    import torch

    original = runner.sample
    n = len(prompts[0])
    steps = len(targets[0])
    keys = {tuple(ids[:64]): i for i, ids in enumerate(prompts)}
    if len(keys) != len(prompts):
        raise ValueError("Expected unique prompt prefixes")
    owners = {}
    seen = [0] * len(prompts)
    differences = [0] * len(prompts)
    schedule = hashlib.sha256()

    def sample(hidden_states, input_batch, grammar_output):
        result = original(hidden_states, input_batch, grammar_output)
        tokens = result[0].sampled_token_ids
        if tokens.shape != (len(input_batch.req_ids), 1):
            raise RuntimeError("Expected one sampled token per row")
        actual = tokens[:, 0].tolist()
        forced = actual.copy()
        shape = []
        for i, request in enumerate(input_batch.req_ids):
            if request not in owners:
                slot = int(input_batch.idx_mapping_np[i])
                signature = runner.req_states.all_token_ids.gpu[slot, :64].tolist()
                owners[request] = keys[tuple(signature)]
            row = owners[request]
            pos = (
                int(input_batch.num_computed_tokens_np[i])
                + int(
                    input_batch.query_start_loc_np[i + 1]
                    - input_batch.query_start_loc_np[i]
                )
                - n
            )
            if check_schedule:
                shape.append((row, int(input_batch.num_computed_tokens_np[i]), pos))
            if pos < 0:
                continue
            if pos != seen[row] or pos >= steps:
                raise RuntimeError("Unexpected prefix position")
            forced[i] = targets[row][pos]
            differences[row] += int(actual[i] != forced[i])
            seen[row] += 1
        if check_schedule:
            schedule.update(json.dumps(shape).encode())
        tokens.copy_(
            torch.tensor(forced, dtype=tokens.dtype, device=tokens.device)[:, None]
        )
        return result

    def finish():
        runner.sample = original
        if seen != [steps] * len(prompts) or len(owners) != len(prompts):
            raise RuntimeError("Incomplete prefix coverage")
        return (differences, schedule.hexdigest()) if check_schedule else differences

    runner.sample = sample
    return finish


def evaluate(engine, a, pool):
    from vllm import SamplingParams

    prompts = rotate_prompts(prompts_for(pool, a.length, a.batch), a.prompt_shift)
    target = None
    for path, steps in (
        ("bf16", 4),
        ("bf16", a.tokens),
        ("bf16", a.tokens),
        ("fused", a.tokens),
    ):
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
        if target is not None:
            engine.collective_rpc(
                "start_teacher", args=([p["prompt_token_ids"] for p in prompts], target)
            )
        params = [
            SamplingParams(
                temperature=0,
                ignore_eos=True,
                min_tokens=steps,
                max_tokens=steps,
                extra_args={
                    "kv_cache_precision": "bf16"
                    if path == "bf16"
                    else precision(i, a.batch, bf16_requests=a.bf16_requests)
                },
            )
            for i in range(a.batch)
        ]
        out = generate_ordered(engine, prompts, params, a.balance_order)
        ids = [list(o.outputs[0].token_ids) for o in out]
        if len(ids) != a.batch or any(len(row) != steps for row in ids):
            raise RuntimeError("Incomplete teacher batch")
        if target is not None:
            ((diff, schedule),) = engine.collective_rpc("finish_teacher")
            if path == "bf16":
                reference_schedule = schedule
            (stats,) = engine.collective_rpc("capacity_stats")
            if stats["address_rows"] - 1 - stats["physical_units"] != 96 * a.state_ids:
                raise RuntimeError("Unexpected GDN ID capacity")
            if a.nd_tile and (stats["logical_block"], stats["actual_tile"]) != (
                1024,
                a.nd_tile,
            ):
                raise RuntimeError("Requested ND layout not active")
            if ids != target or (path == "bf16" and any(diff)):
                raise RuntimeError("Teacher replay or reference mismatch")
            print(
                "TEACHER",
                json.dumps(
                    {
                        "path": path,
                        "length": a.length,
                        "batch": a.batch,
                        "tokens": steps,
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
                        "unpad_gdn": a.unpad_gdn,
                        "mib": a.mib,
                        "resident": a.resident,
                        "min_steps": a.min_steps,
                        "changed": diff,
                        "matched_schedule": schedule == reference_schedule,
                        "active": stats["active"],
                        "fresh_rows": stats["fresh_rows"],
                        "paired_replay": stats["paired_replay"],
                        "chunk": a.chunk if a.chunk is not None else a.length // 2,
                        "replay": stats["replay"],
                    }
                ),
                flush=True,
            )
        elif steps == a.tokens:
            target = ids
