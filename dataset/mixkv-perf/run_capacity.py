"""Measure a fixed queue under a shared KV budget on a single worker."""

import argparse
import json
import time
from pathlib import Path

from capacity_order import generate_ordered, rotate_prompts
from run_budget import BudgetWorker, metrics, precision, prompts_for


class CapacityWorker(BudgetWorker):
    def trace_replays(self, directory, batch, skip):
        """Profile six complete steady decode steps, outside throughput measurements."""
        import torch
        from torch_npu import profiler
        from vllm_ascend.attention.mixed_kv import active_mixed_kv_step

        model = self.get_model()
        forward = model.forward
        graph = self._mixed_graph
        trace = profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(directory),
        )
        seen = 0
        previous = None
        self._trace_done = None

        def traced(*args, **kwargs):
            nonlocal seen, previous
            step = active_mixed_kv_step.get()
            if (
                self._trace_done
                or step is None
                or len(step.request_ids) != batch
                or step.request_ids != step.decode_request_ids
            ):
                if skip < seen < skip + 6:
                    raise RuntimeError("Interrupted decode window")
                seen = 0
                return forward(*args, **kwargs)
            if previous != step.request_ids:
                if skip < seen < skip + 6:
                    raise RuntimeError("Decode batch changed during profiling")
                previous = step.request_ids
                seen = 0
            if seen == skip:
                torch.npu.synchronize()
                trace.start()
            before = graph.counts["replay"]
            out = forward(*args, **kwargs)
            if seen >= skip and graph.counts["replay"] != before + 1:
                raise RuntimeError("Expected an established decode graph")
            seen += 1
            if seen == skip + 6:
                torch.npu.synchronize()
                trace.stop()
                self._trace_done = {
                    "rows": batch,
                    "int8": sum(step.formats[r][0] == "int8" for r in step.request_ids),
                }
            return out

        model.forward = traced

    def trace_done(self):
        return self._trace_done

    def calibration_peak(self):
        implementations = [
            layer.self_attn.attn.impl
            for layer in self._mixed_graph.layers
            if hasattr(layer, "self_attn")
        ]
        if len(implementations) != 8 or not all(
            hasattr(impl, "_nd_scale") for impl in implementations
        ):
            raise RuntimeError("Expected eight calibrated ND attention layers")
        peaks = {getattr(impl, "_nd_peak", 110) for impl in implementations}
        if len(peaks) != 1:
            raise RuntimeError("Inconsistent layer calibration")
        return peaks.pop()

    def start_teacher(self, prompts, targets):
        from capacity_teacher import install

        self._finish_teacher = install(
            self.model_runner, prompts, targets, check_schedule=True
        )

    def finish_teacher(self):
        return self._finish_teacher()

    def select_capacity(
        self,
        path,
        batch,
        eager,
        resident,
        min_steps=1,
        capture_map=False,
        direct_fia=False,
        prefill_span=False,
        prefill_tile=False,
        fresh_kv=False,
        bf16_requests=None,
        paired_kv=False,
    ):
        from vllm_ascend.attention.mixed_kv import active_mixed_kv_step

        self.select_budget_path(path, batch, batch >= 24)
        if bf16_requests is not None and path == "fused":
            if not hasattr(self._mixed_graph, "bf16_requests"):
                raise RuntimeError("Missing custom BF16 group support")
            self._mixed_graph.bf16_requests = bf16_requests
        if paired_kv and path == "fused":
            if not hasattr(self._mixed_graph, "paired_kv"):
                raise RuntimeError("Missing paired KV backend patch")
            self._mixed_graph.paired_kv = True
        if prefill_span or prefill_tile:
            if not hasattr(self._mixed_graph, "prefill_tile"):
                raise RuntimeError("Missing ND prefill patch")
            self._mixed_graph.prefill_span = prefill_span
            self._mixed_graph.prefill_tile = prefill_tile
            if fresh_kv and not hasattr(self._mixed_graph, "fresh_kv"):
                raise RuntimeError("Missing fresh KV backend patch")
            self._mixed_graph.fresh_kv = fresh_kv
        if direct_fia:
            if not hasattr(self._mixed_graph, "direct_fia"):
                raise RuntimeError("Missing direct FIA patch")
            self._mixed_graph.direct_fia = True
        if capture_map:
            if not hasattr(self._mixed_graph, "capture_map"):
                raise RuntimeError("Missing graph map patch")
            self._mixed_graph.capture_map = True
        if resident:
            if not hasattr(self._mixed_graph, "resident_limit"):
                raise RuntimeError("Resident graphs require the matching backend patch")
            self._mixed_graph.resident_limit = resident
            if min_steps > 1:
                if not hasattr(self._mixed_graph, "resident_min_steps"):
                    raise RuntimeError("Backend lacks delayed graph capture")
                self._mixed_graph.resident_min_steps = min_steps
        if eager:
            self._mixed_graph.enabled = False
            self._mixed_graph.tail_enabled = False
        model = self.get_model()
        forward = model.forward
        self._before_capacity = self._mixed_graph.stats()
        peaks = self._capacity = {"active": 0, "decode": 0, "units": 0, "pages": 0}

        def measure(*args, **kwargs):
            step = active_mixed_kv_step.get()
            if step is not None and step.packed is not None:
                packed = step.packed
                if packed.conversions is not None:
                    raise RuntimeError("Unexpected precision conversion")
                peaks["active"] = max(peaks["active"], len(step.request_ids))
                peaks["decode"] = max(peaks["decode"], len(step.decode_request_ids))
                peaks["units"] = max(peaks["units"], packed.used_units)
                peaks["pages"] = max(peaks["pages"], packed.used_pages)
                peaks["address_rows"] = packed.addresses.shape[0]
                peaks["physical_units"] = (
                    self.model_runner.kv_cache_config.num_blocks - 1
                )
                peaks["logical_block"] = getattr(packed, "logical_block_size", 640)
                peaks["actual_tile"] = getattr(packed, "c8_tile", 128)
            return forward(*args, **kwargs)

        model.forward = measure

    def capacity_stats(self):
        after = self._mixed_graph.stats()
        return (
            self._capacity
            | {
                "resident_graphs": sum(
                    g.graph is not None
                    for g in getattr(self._mixed_graph, "resident_graphs", {}).values()
                ),
                "peak_reserved": after.get("peak_reserved", 0),
            }
            | {
                k: after.get(k, 0) - self._before_capacity.get(k, 0)
                for k in (
                    "replay",
                    "tail_replay",
                    "eager",
                    "extra_calls",
                    "capture",
                    "tail_capture",
                    "span_rows",
                    "tiled_rows",
                    "fresh_rows",
                    "paired_replay",
                )
            }
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument(
        "--quality",
        type=Path,
        help="Run paired task checks using the harness directory",
    )
    p.add_argument("--batch", type=int, choices=(8, 16, 24, 32), required=True)
    p.add_argument("--length", type=int, choices=(16384, 32768), required=True)
    p.add_argument(
        "--tokens", type=int, choices=(96, 512, 1024, 2048, 3072, 4096), default=96
    )
    p.add_argument("--mib", type=int, default=13312)
    p.add_argument("--eager", action="store_true", help="Disable both decode graphs")
    p.add_argument(
        "--settle",
        action="store_true",
        help="Warm two extra full pairs before measurement",
    )
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--long-quality", action="store_true")
    p.add_argument("--single-gate", action="store_true")
    p.add_argument("--short-events", action="store_true")
    p.add_argument("--transfer-suite", action="store_true")
    p.add_argument("--allow-readonly-int8", action="store_true")
    p.add_argument("--quality-holdout", action="store_true")
    p.add_argument("--protect-tools", action="store_true")
    p.add_argument(
        "--protect-order",
        action="store_true",
        help="Route tasks declaring a dependence on event order to BF16 KV",
    )
    p.add_argument("--holdout-seed", type=int, default=245)
    p.add_argument("--quality-steady", action="store_true")
    p.add_argument("--nd-tile", type=int, choices=(128, 256, 512))
    p.add_argument("--weight-nz", action="store_true")
    p.add_argument("--async-nd", action="store_true")
    p.add_argument("--capture-map", action="store_true")
    p.add_argument("--direct-fia", action="store_true")
    p.add_argument("--prefill-span", action="store_true")
    p.add_argument("--fresh-kv", action="store_true")
    p.add_argument("--prefill-tile", action="store_true")
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--trace-skip", type=int, default=12)
    p.add_argument("--trace-rows", type=int, nargs=2, metavar=("BF16", "MIXED"))
    p.add_argument("--probe-state", action="store_true")
    p.add_argument("--state-ids", action="store_true")
    p.add_argument("--unpad-gdn", action="store_true")
    p.add_argument("--compact-static-nd", action="store_true")
    p.add_argument("--reserve-generation", action="store_true")
    p.add_argument("--min-steps", type=int, default=1)
    p.add_argument("--resident", type=int, default=0)
    p.add_argument("--chunk", type=int)
    p.add_argument("--align-prefill", action="store_true")
    p.add_argument(
        "--balance-order",
        type=int,
        nargs="?",
        const=1,
        default=0,
        help="BF16 requests per group of one-quarter BF16 and three-quarters INT8",
    )
    p.add_argument("--active-limit", type=int, default=32)
    p.add_argument("--paired-kv", action="store_true")
    p.add_argument("--bf16-requests", type=int)
    p.add_argument("--prompt-shift", type=int, default=0)
    p.add_argument("--interleave", action="store_true")
    a = p.parse_args()
    if a.single_gate and not a.short_events:
        p.error("--single-gate requires --short-events")
    if a.short_events and not a.transfer_suite:
        p.error("--short-events requires --transfer-suite")
    if a.transfer_suite and (not a.quality_steady or a.quality_holdout):
        p.error("--transfer-suite requires --quality-steady without --quality-holdout")
    if a.allow_readonly_int8 and not a.transfer_suite:
        p.error("--allow-readonly-int8 requires --transfer-suite")
    if a.protect_order and not (
        a.protect_tools and (a.quality_holdout or a.transfer_suite)
    ):
        p.error(
            "--protect-order requires --protect-tools and a suite with event metadata"
        )
    if a.holdout_seed != 245 and not a.quality_holdout:
        p.error("--holdout-seed requires --quality-holdout")
    if a.quality_holdout and not a.long_quality:
        p.error("--quality-holdout requires --long-quality")
    if a.quality_steady and (
        not a.long_quality or not a.protect_tools or a.balance_order or a.settle
    ):
        p.error(
            "Steady task checks require --long-quality --protect-tools and original queue order"
        )
    if a.protect_tools and not a.quality:
        p.error("--protect-tools requires --quality")
    if a.long_quality and not a.quality:
        p.error("--long-quality requires --quality")
    if a.fresh_kv and not a.prefill_tile:
        p.error("--fresh-kv requires --prefill-tile")
    if (a.prefill_tile or a.prefill_span) and not a.compact_static_nd:
        p.error("Prefill optimizations require --compact-static-nd")
    if a.direct_fia and (a.eager or not a.compact_static_nd):
        p.error("Direct FIA requires compact ND graphs")
    if (a.trace_rows or a.trace_skip != 12) and not a.trace_dir:
        p.error("Window selection requires --trace-dir")
    if (
        a.trace_skip < 0
        or a.trace_skip + 6 >= a.tokens
        or (a.trace_rows and not all(1 <= x <= a.batch for x in a.trace_rows))
    ):
        p.error("Invalid trace window or row counts")
    if a.trace_dir and (a.quality or a.teacher or a.probe_state or a.settle or a.eager):
        p.error("Decode profiling needs a separate graph run")
    if a.probe_state and (
        (a.length, a.batch, a.tokens) != (32768, 32, 3072)
        or a.quality
        or a.teacher
        or a.balance_order
        or a.interleave
        or a.settle
        or a.eager
    ):
        p.error("State pressure probe needs a separate 32K/32/3072 graph run")
    if a.async_nd and not (a.unpad_gdn and a.reserve_generation):
        p.error("Async ND requires --unpad-gdn and --reserve-generation")
    if a.state_ids and not (a.unpad_gdn and a.reserve_generation):
        p.error("Extra state IDs require --unpad-gdn and --reserve-generation")
    if a.prompt_shift and (
        not 0 < a.prompt_shift < a.batch
        or a.protect_tools
        or a.trace_dir
        or a.probe_state
    ):
        p.error("Prompt shift applies only to a fixed queue or teacher run")
    if a.paired_kv and (not a.capture_map or not a.direct_fia or a.probe_state):
        p.error("Paired KV requires direct FIA and captured map")
    if a.bf16_requests is not None and (
        not 0 < a.bf16_requests < a.batch
        or a.interleave
        or a.balance_order
        or a.protect_tools
        or a.probe_state
        or not a.compact_static_nd
        or a.eager
    ):
        p.error(
            "--bf16-requests needs a mixed, contiguous, fixed-policy ND graph batch"
        )
    if a.active_limit != 32 and not (a.settle and 1 <= a.active_limit <= a.batch):
        p.error("Custom active limit requires a settled batch at least as large")
    if not 0 <= a.balance_order <= a.batch // 4:
        p.error("Invalid balanced group width")
    if a.balance_order and a.interleave:
        p.error("Queue balancing must preserve the original KV assignments")
    if (a.nd_tile or a.unpad_gdn) and not a.compact_static_nd:
        p.error("ND layout options require --compact-static-nd")
    if a.min_steps < 1 or (a.min_steps > 1 and not a.resident):
        p.error("Delayed capture requires resident graphs and positive step count")
    if a.resident < 0 or (a.eager and a.resident):
        p.error("Require nonnegative graph limit and compatible mode")
    chunk = a.chunk if a.chunk is not None else a.length // 2
    if a.align_prefill and (not a.async_nd or chunk != a.length // 2 + 32):
        p.error("Aligned prefill requires async ND and --chunk length/2 + 32")
    if not 32 <= chunk < a.length:
        p.error("Require a chunk between 32 and length - 1")
    from vllm import LLM, SamplingParams

    engine = LLM(
        worker_extension_cls="run_capacity.CapacityWorker",
        model=a.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=a.async_nd,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=a.length + a.tokens,
        block_size=1024 if a.nd_tile else 128,
        max_num_seqs=a.active_limit,
        max_num_batched_tokens=chunk,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=a.mib << 20,
        disable_log_stats=False,
        additional_config={
            **({"weight_nz_mode": 2} if a.weight_nz else {}),
            "mixed_kv_cache_config": {
                "enabled": True,
                "trace": False,
                "packed_pages": True,
                **({"nd_align_prefill": True} if a.align_prefill else {}),
                **({"nd_async": True} if a.async_nd else {}),
                **({"nd_state_ids": True} if a.state_ids else {}),
                **({"nd_unpad_gdn": True} if a.unpad_gdn else {}),
                **({"nd_c8_tile": a.nd_tile} if a.nd_tile else {}),
                **({"compact_static_nd": True} if a.compact_static_nd else {}),
                **({"reserve_generation": True} if a.reserve_generation else {}),
                "paged_qdq": False,
                "optimize_decode": True,
                "fuse_decode_kv": False,
                "downshift_watermark": 0.0,
            },
        },
    )
    records = Path(__file__).with_name("mixed-3way.jsonl").read_text().splitlines()
    pool = engine.get_tokenizer().encode(
        "\n".join(json.loads(r)["prompt"] for r in records), add_special_tokens=False
    )
    if a.probe_state:
        # Isolate the twenty INT8 requests left after the first mixed wave.
        engine.collective_rpc(
            "select_capacity",
            args=(
                "fused",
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
        params = SamplingParams(
            temperature=0,
            max_tokens=a.tokens,
            min_tokens=a.tokens,
            ignore_eos=True,
            extra_args={"kv_cache_precision": "int8"},
        )
        out = engine.generate(prompts_for(pool, a.length, 20), params, use_tqdm=False)
        if len(out) != 20 or any(len(o.outputs[0].token_ids) != a.tokens for o in out):
            raise RuntimeError("Incomplete state pressure probe")
        (stats,) = engine.collective_rpc("capacity_stats")
        print(
            "STATE",
            json.dumps({**stats, "preemptions": metrics(out)["preemptions"]}),
            flush=True,
        )
        return
    if a.teacher:
        if a.eager or a.interleave or a.quality or a.settle:
            p.error(
                "Teacher checks require a dedicated graph run with original precision assignments"
            )
        from capacity_teacher import evaluate

        return evaluate(engine, a, pool)
    if a.quality:
        if a.tokens < 256 or a.eager or a.interleave:
            p.error(
                "Quality checks require >=256 token capacity, original precision assignments and graph mode"
            )
        from capacity_quality import evaluate

        return evaluate(engine, a, pool)
    trace_reference = {}
    runs = [-1, -2, -3, 0, 1, 2, 3] if a.settle else range(-1, 4)
    for run in [-1, 0, 1] if a.trace_dir else runs:
        limit = 4 if run == -1 else a.tokens
        paths = ["bf16", "fused"]
        if (run + a.batch // 8 + a.length // 16384) % 2:
            paths.reverse()
        for path in paths:
            engine.collective_rpc(
                "select_capacity",
                args=(
                    path,
                    a.batch,
                    a.eager,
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
            prompts = rotate_prompts(
                prompts_for(pool, a.length, a.batch), a.prompt_shift
            )
            params = [
                SamplingParams(
                    temperature=0,
                    max_tokens=limit,
                    min_tokens=limit,
                    ignore_eos=True,
                    extra_args={
                        "kv_cache_precision": "bf16"
                        if path == "bf16"
                        else precision(i, a.batch, a.interleave, a.bf16_requests)
                    },
                )
                for i in range(a.batch)
            ]
            if a.trace_dir and run == 1:
                engine.collective_rpc(
                    "trace_replays",
                    args=(
                        str(a.trace_dir.resolve() / path),
                        a.trace_rows[int(path == "fused")] if a.trace_rows else a.batch,
                        a.trace_skip,
                    ),
                )
            start = time.perf_counter()
            out = generate_ordered(engine, prompts, params, a.balance_order)
            elapsed = time.perf_counter() - start
            ids = [list(o.outputs[0].token_ids) for o in out]
            if len(ids) != a.batch or any(len(x) != limit for x in ids):
                raise RuntimeError("Incomplete batch")
            (stats,) = engine.collective_rpc("capacity_stats")
            if a.nd_tile and (stats["logical_block"], stats["actual_tile"]) != (
                1024,
                a.nd_tile,
            ):
                raise RuntimeError("Requested ND layout not active")
            timings = metrics(out)
            first = min(o.metrics.last_token_ts for o in out)
            row = dict(
                batch=a.batch,
                length=a.length,
                mib=a.mib,
                tokens=a.tokens,
                reserve_generation=a.reserve_generation,
                compact_static_nd=a.compact_static_nd,
                nd_tile=a.nd_tile,
                unpad_gdn=a.unpad_gdn,
                state_ids=a.state_ids,
                weight_nz=a.weight_nz,
                capture_map=a.capture_map,
                direct_fia=a.direct_fia,
                prefill_span=a.prefill_span,
                prefill_tile=a.prefill_tile,
                fresh_kv=a.fresh_kv,
                bf16_requests=a.bf16_requests,
                paired_kv=a.paired_kv,
                async_nd=a.async_nd,
                align_prefill=a.align_prefill,
                eager_only=a.eager,
                resident=a.resident,
                min_steps=a.min_steps,
                settle=a.settle,
                chunk=chunk,
                interleave=a.interleave,
                prompt_shift=a.prompt_shift,
                balance_order=a.balance_order,
                active_limit=a.active_limit,
                path=path,
                run=run,
                seconds=elapsed,
                last_first_s=max(o.metrics.first_token_ts for o in out)
                - min(o.metrics.queued_ts for o in out),
                tail_s=max(o.metrics.last_token_ts for o in out)
                - max(o.metrics.first_token_ts for o in out),
                late=sum(o.metrics.scheduled_ts >= first for o in out),
                **timings,
                **stats,
                ids=ids,
            )
            if a.trace_dir:
                if run == 0:
                    trace_reference[path] = ids
                if run == 1:
                    (window,) = engine.collective_rpc("trace_done")
                    if not window or ids != trace_reference[path]:
                        raise RuntimeError("Missing trace or changed greedy IDs")
                    print(
                        "WINDOW",
                        json.dumps(
                            {
                                "length": a.length,
                                "batch": a.batch,
                                "path": path,
                                "steps": 6,
                                "skip": a.trace_skip,
                                "tokens": a.tokens,
                                "balance_order": a.balance_order,
                                "active_limit": a.active_limit,
                                **window,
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
                                "chunk": chunk,
                                "replay": stats["replay"],
                            }
                        ),
                        flush=True,
                    )
                continue
            print("SETTLE" if run < -1 else "CAPACITY", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
