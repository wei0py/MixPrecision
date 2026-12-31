"""Time a fixed queue with the same requested KV budget across engines."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from run_context_bench import prompts_for

WARMUP_TOKENS = 4


def context_limit(length, tokens):
    return max(2048, length + max(WARMUP_TOKENS, tokens))


def precision(i, batch, interleave=False, bf16_requests=None):
    if bf16_requests is not None:
        if interleave or not 0 < bf16_requests < batch:
            raise ValueError("Expected a contiguous mixed precision assignment")
        return "bf16" if i < bf16_requests else "int8"
    high = i % 4 == 0 if interleave else i < batch // 4
    return "bf16" if high else "int8"


def metrics(outputs):
    samples = [o.metrics for o in outputs]
    if any(s is None or not s.first_token_ts for s in samples):
        raise RuntimeError("Missing request timing")
    return {
        "queue_ms": 1000
        * sum(s.scheduled_ts - s.queued_ts for s in samples)
        / len(samples),
        "prefill_ms": 1000
        * sum(s.first_token_ts - s.scheduled_ts for s in samples)
        / len(samples),
        "decode_ms": 1000
        * sum(s.last_token_ts - s.first_token_ts for s in samples)
        / len(samples),
        "preemptions": sum(s.num_preemptions for s in samples),
    }


def install_probe(model, events=False):
    """Time CPU calls for the language stack. Do not synchronize the device."""
    from time import perf_counter

    if events:
        import torch

    core = model.language_model.model
    stats = []
    handles = []

    def install(module, name):
        start = 0.0

        def before(mod, args, kwargs):
            nonlocal start
            if name == "stack" and module is core.layers[0]:
                hidden = (
                    kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                )
                stats.append(
                    {
                        "rows": hidden.shape[0],
                        "stack": 0.0,
                        "mlp": 0.0,
                        "linear": 0.0,
                        "full": 0.0,
                    }
                )
            if events:
                start = torch.npu.Event(enable_timing=True)
                start.record()
            else:
                start = perf_counter()

        def after(*unused):
            if events:
                end = torch.npu.Event(enable_timing=True)
                end.record()
                stats[-1].setdefault("events", []).append((name, start, end))
            else:
                stats[-1][name] += (perf_counter() - start) * 1000

        handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(module.register_forward_hook(after))

    for layer in core.layers:
        install(layer, "stack")
        install(layer.mlp, "mlp")
        if hasattr(layer, "linear_attn"):
            install(layer.linear_attn, "linear")
        else:
            install(layer.self_attn, "full")
    model._mix_probe = stats, handles
    return len(handles)


def remove_probe(model):
    stats, handles = model._mix_probe
    for h in handles:
        h.remove()
    if stats and "events" in stats[0]:
        import torch

        torch.npu.synchronize()
        for step in stats:
            for name, start, end in step.pop("events"):
                step[name] += start.elapsed_time(end)
    del model._mix_probe
    return stats


def mlp_replay(forward, batch, counters):
    """Only capture the stateless dense MLP. Keep KV and state updates eager."""
    import torch

    graph = None
    source = output = None
    warm = 0

    def apply(x):
        nonlocal source, output, graph, warm
        if x.ndim != 2 or x.shape[0] != batch:
            return forward(x)
        if warm < 2:
            warm += 1
            return forward(x)
        if graph is None:
            source = x.clone()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = forward(source)
            counters["captures"] += 1
        elif (
            x.shape != source.shape
            or x.dtype != source.dtype
            or x.device != source.device
        ):
            return forward(x)
        else:
            source.copy_(x)
        graph.replay()
        counters["replays"] += 1
        return output.clone()

    return apply


def crossover_order(run, tokens, reverse=False, int8_split=False):
    paths = ["base", "fused", "bf16"] if tokens == 96 else ["fused", "bf16"]
    if int8_split:
        paths = ["unsplit", "fused", "bf16"]
    if reverse:
        paths.reverse()
    offset = max(0, run - 1) % len(paths)
    return paths[offset:] + paths[:offset]


class BudgetWorker:
    def select_budget_path(self, path, batch, int8_split=False):
        """Keep separate decode captures per KV layout, switch only between batches."""
        model = self.get_model()
        if not hasattr(self, "_budget_graphs"):
            self._budget_graphs = {}
            self._budget_forward = model.forward
        if path not in self._budget_graphs:
            model.forward = self._budget_forward
            self.install_mixed_graph(
                True,
                False,
                path == "bf16",
                True,
                batch,
                fused=True,
                fused_prefill=path in ("fused", "unsplit"),
                split="int8" if int8_split and path == "fused" else False,
            )
            self._budget_graphs[path] = self._mixed_graph
        self._mixed_graph = self._budget_graphs[path]
        model.forward = self._mixed_graph.run

    def install_mixed_graph(
        self,
        enabled,
        audit,
        all_bf16,
        paged,
        batch,
        split=False,
        fused=False,
        bf16_chunk=False,
        chunk_graph_size=0,
        fused_prefill=False,
    ):
        from vllm_ascend.attention.mixed_decode_graph import MixedDecodeGraph

        options = {"paged": True, "batch": batch} if paged else {}
        if split or fused:
            options.update(split_fia=split, fused_map=fused)
        if fused_prefill:
            options["fused_prefill"] = True
        if chunk_graph_size:
            options["chunk_graph_size"] = chunk_graph_size
        if bf16_chunk:
            options["bf16_chunk"] = True
        self._mixed_graph = MixedDecodeGraph(
            self.get_model(), enabled, audit, all_bf16, **options
        )

    def mixed_graph_stats(self):
        return self._mixed_graph.stats()

    def install_mlp_replay(self, batch):
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP

        layers = self.get_model().language_model.model.layers
        if not all(isinstance(layer.mlp, Qwen3MoeMLP) for layer in layers):
            raise ValueError("Only Qwen dense MLPs supported")
        self._mlp_counts = {"captures": 0, "replays": 0, "layers": len(layers)}
        for layer in layers:
            layer.mlp.forward = mlp_replay(layer.mlp.forward, batch, self._mlp_counts)

    def mlp_counts(self):
        return self._mlp_counts

    def start_budget_probe(self, events=False):
        return install_probe(self.get_model(), events)

    def stop_budget_probe(self):
        return remove_probe(self.get_model())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", required=True, choices=("bf16", "packed", "qdq", "fixed"))
    p.add_argument("--length", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--mib", type=int, default=8192)
    p.add_argument(
        "--crossover",
        action="store_true",
        help="Alternate packed KV paths on one worker",
    )
    p.add_argument("--reverse-order", action="store_true")
    p.add_argument(
        "--long-outputs",
        action="store_true",
        help="Append 512 and 1024 token comparisons",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument(
        "--graph",
        action="store_true",
        help="Request decode graph capture for the specified batch",
    )
    p.add_argument("--metrics", action="store_true")
    p.add_argument("--interleave", action="store_true")
    p.add_argument(
        "--host-profile",
        action="store_true",
        help="Time module calls during short decode",
    )
    p.add_argument(
        "--event-profile",
        action="store_true",
        help="Record NPU stream intervals for short decode",
    )
    p.add_argument(
        "--mlp-graph",
        action="store_true",
        help="Replay dense Qwen MLPs only, keeping the model eager",
    )
    p.add_argument(
        "--mixed-graph",
        action="store_true",
        help="Capture fixed mixed decode inside the eager runner",
    )
    p.add_argument(
        "--first-distribution",
        type=Path,
        help="Save first-token log probabilities for a separate one-token quality run",
    )
    p.add_argument(
        "--chunk-graph",
        action="store_true",
        help="Replay fixed-size dense segments in prefill and mixed steps",
    )
    p.add_argument(
        "--fused-prefill",
        action="store_true",
        help="Fuse INT8 page preparation for BF16 TND prefill",
    )
    p.add_argument(
        "--bf16-chunk",
        action="store_true",
        help="Use BF16 for the current prefill chunk and retain quantized history",
    )
    p.add_argument(
        "--int8-split",
        action="store_true",
        help="Split only full INT8 decode groups of 18 or 24 at row 12",
    )
    p.add_argument(
        "--split-fia",
        action="store_true",
        help="Split selected FIA decode groups in paged graphs",
    )
    p.add_argument(
        "--fused-map",
        action="store_true",
        help="Refresh paged graph addresses using Triton",
    )
    p.add_argument(
        "--audit-state",
        action="store_true",
        help="Fingerprint active KV and GDN rows after each eligible step. Exclude these runs from timing.",
    )
    p.add_argument(
        "--packed-bf16",
        action="store_true",
        help="Request all BF16 rows on the packed backend as a matched control",
    )
    p.add_argument(
        "--paged-graph",
        action="store_true",
        help="Use the cross-page FIA probe for mixed graph or state audit",
    )
    p.add_argument(
        "--prefix-log",
        type=Path,
        help="Recorded 32K batch-16 BF16 crossover log for a separate diagnostic",
    )
    p.add_argument(
        "--prefix-group",
        action="store_true",
        help="Use 4+12 full BF16 decode groups only in the prefix diagnostic",
    )
    p.add_argument(
        "--prefix-early",
        action="store_true",
        help="Group eager BF16 decode rows in the prefix diagnostic",
    )
    a = p.parse_args()
    if (a.prefix_group or a.prefix_early) and not (a.prefix_log and a.packed_bf16):
        p.error("Prefix grouping needs --prefix-log and --packed-bf16")
    if a.prefix_log:
        if (
            (a.length, a.batch, a.tokens, a.chunk, a.repeats)
            != (32768, 16, 1024, 16384, 1)
            or not (a.mixed_graph and a.paged_graph and a.fused_map)
            or a.crossover
            or a.interleave
            or a.split_fia
            or a.audit_state
            or a.chunk_graph
            or a.bf16_chunk
        ):
            p.error(
                "Prefix diagnostic requires a 32K batch-16 paged graph, 1024 context allowance, one repeat"
            )
        from prefix_probe import read_prefix

        reference = read_prefix(a.prefix_log)
    if (a.reverse_order or a.long_outputs) and not a.crossover:
        p.error("Order and output sweeps require --crossover")
    if a.crossover and (
        not (a.mixed_graph and a.paged_graph and a.fused_map and a.metrics)
        or a.audit_state
        or a.bf16_chunk
        or a.fused_prefill
        or a.packed_bf16
        or a.chunk_graph
        or a.interleave
        or a.split_fia
        or a.chunk >= a.length
        or a.tokens not in (96, 512, 1024)
        or a.repeats != 4
        or a.batch not in (8, 16, 24, 32)
        or os.getenv("MIXKV_FAST_IO") != "1"
    ):
        p.error(
            "Crossover needs paged mixed graph, fused map, fast IO, metrics, 96/512/1024 tokens and 4 repeats"
        )
    if a.first_distribution and (
        a.tokens != 1 or a.repeats != 1 or a.first_distribution.exists()
    ):
        p.error("Use a new file, --tokens 1 and --repeats 1 for a distribution probe")
    if a.chunk_graph and (
        not a.mixed_graph
        or not a.paged_graph
        or a.chunk not in (8192, 16384)
        or a.chunk >= a.length
    ):
        p.error(
            "--chunk-graph needs paged mixed graph and a full 8K/16K chunk smaller than the input"
        )
    if a.fused_prefill and (
        not a.paged_graph
        or a.packed_bf16
        or a.bf16_chunk
        or a.chunk >= a.length
        or os.getenv("MIXKV_FAST_IO") != "1"
    ):
        p.error("--fused-prefill requires chunked mixed paged execution with fast IO")
    if a.bf16_chunk and (not a.paged_graph or a.packed_bf16 or a.chunk >= a.length):
        p.error(
            "--bf16-chunk requires a mixed paged worker with chunk smaller than prompt length"
        )
    if a.int8_split and (
        a.split_fia
        or a.packed_bf16
        or not a.paged_graph
        or not a.mixed_graph
        or a.batch not in (24, 32)
    ):
        p.error("--int8-split requires a mixed paged graph at batch 24 or 32")
    if (a.split_fia or a.fused_map) and not (a.paged_graph and a.mixed_graph):
        p.error("FIA experiments need --mixed-graph --paged-graph")
    if a.paged_graph and not (a.mixed_graph or a.audit_state):
        p.error("--paged-graph requires --mixed-graph or --audit-state")
    if a.packed_bf16 and (a.mode != "packed" or a.interleave):
        p.error("Packed BF16 requires packed mode without interleaving")
    mixed_probe = a.mixed_graph or a.audit_state
    if mixed_probe and (
        a.mode != "packed"
        or a.graph
        or a.mlp_graph
        or a.event_profile
        or a.host_profile
    ):
        p.error("Mixed decode graph requires packed mode without other probes")
    if mixed_probe and os.getenv("MIXKV_EXPERIMENT_ND") != "1":
        p.error("Mixed decode graph needs native ND")
    if a.mlp_graph and (a.graph or a.host_profile or a.event_profile):
        p.error("Run the MLP graph trial separately")
    if a.event_profile and a.host_profile:
        p.error("Use one profiler per process")
    profiling = a.event_profile or a.host_profile
    if a.graph and profiling:
        p.error("Layer hooks require eager mode")
    if profiling and (a.length != 320 or a.batch != 16 or a.tokens < 3):
        p.error("Profiling expects 16 requests of length 320 and at least 3 outputs")
    if min(a.length, a.batch, a.mib, a.repeats, a.tokens, a.chunk) < 1 or a.batch % 4:
        p.error("Positive arguments and a batch divisible by four required")
    from vllm import LLM, SamplingParams

    native = a.mode in ("fixed", "packed") and os.getenv("MIXKV_EXPERIMENT_ND") == "1"
    if native:
        from importlib.util import find_spec

        if not find_spec("vllm_ascend.attention.experimental_nd"):
            p.error("Native mode requires the experimental ND model patch")
    config = {}
    if a.mode != "bf16":
        config["mixed_kv_cache_config"] = {
            "enabled": True,
            "trace": False,
            "packed_pages": a.mode == "packed",
            "paged_qdq": a.mode == "qdq",
            "optimize_decode": a.mode != "qdq",
            "fuse_decode_kv": a.mode == "fixed",
            "downshift_watermark": 0.0,
        }
    worker = (
        {"worker_extension_cls": "run_budget.BudgetWorker"}
        if profiling or a.mlp_graph or mixed_probe
        else {}
    )
    if a.prefix_log:
        worker["worker_extension_cls"] = "prefix_probe.PrefixWorker"
    engine = LLM(
        **worker,
        model=a.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=not a.graph,
        **(
            {
                "compilation_config": {
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "cudagraph_capture_sizes": [a.batch],
                }
            }
            if a.graph
            else {}
        ),
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=context_limit(a.length, 1024 if a.long_outputs else a.tokens),
        block_size=128,
        max_num_seqs=a.batch,
        max_num_batched_tokens=a.chunk,
        enable_chunked_prefill=True,
        **(
            {"max_logprobs": -1, "logprobs_mode": "raw_logprobs"}
            if a.first_distribution
            else {}
        ),
        kv_cache_memory_bytes=a.mib << 20,
        disable_log_stats=not a.metrics,
        additional_config=config,
    )
    if a.mlp_graph:
        engine.collective_rpc("install_mlp_replay", args=(a.batch,))
    if mixed_probe and not a.crossover:
        engine.collective_rpc(
            "install_mixed_graph",
            args=(
                a.mixed_graph,
                a.audit_state,
                a.packed_bf16,
                a.paged_graph,
                a.batch,
                "int8" if a.int8_split else a.split_fia,
                a.fused_map,
                a.bf16_chunk,
                a.chunk if a.chunk_graph else 0,
                a.fused_prefill,
            ),
        )
    records = Path(__file__).with_name("mixed-3way.jsonl").read_text().splitlines()
    pool = engine.get_tokenizer().encode(
        "\n".join(json.loads(r)["prompt"] for r in records), add_special_tokens=False
    )
    schedule = (
        (tokens, run, path)
        for tokens in (
            [t for t in (96, 512, 1024) if t >= a.tokens]
            if a.long_outputs
            else [a.tokens]
        )
        for run in range(-1 if tokens == a.tokens else 0, a.repeats)
        for path in (
            crossover_order(run, tokens, a.reverse_order, a.int8_split)
            if a.crossover
            else [None]
        )
    )
    for tokens, run, path in schedule:
        if a.crossover:
            engine.collective_rpc(
                "select_budget_path", args=(path, a.batch, a.int8_split)
            )
            a.packed_bf16 = path == "bf16"
            a.fused_prefill = path in ("fused", "unsplit")
        limit = WARMUP_TOKENS if run < 0 else tokens
        if a.prefix_log and run == 0:
            limit = 770
            engine.collective_rpc(
                "install_prefix", args=(reference, a.prefix_group, a.prefix_early)
            )
        prompts = prompts_for(pool, a.length, a.batch)
        params = [
            SamplingParams(
                temperature=0,
                logprobs=-1 if a.first_distribution and run == 0 else None,
                max_tokens=limit,
                min_tokens=limit,
                ignore_eos=True,
                extra_args={
                    "kv_cache_precision": "bf16"
                    if a.packed_bf16
                    else precision(i, a.batch, a.interleave)
                }
                if config
                else None,
            )
            for i in range(a.batch)
        ]
        profile = profiling and run >= 0
        if profile:
            engine.collective_rpc("start_budget_probe", args=(a.event_profile,))
        start = time.perf_counter()
        outputs = engine.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        if profile:
            (stats,) = engine.collective_rpc("stop_budget_probe")
            steady = [s for s in stats[1:-1] if s["rows"] == a.batch]
            if not steady:
                raise RuntimeError(
                    f"No full batch steps among {[s['rows'] for s in stats]}"
                )
            means = {
                k: statistics.mean(s[k] for s in steady)
                for k in ("stack", "mlp", "linear", "full")
            }
            print(
                "EVENT" if a.event_profile else "HOST",
                json.dumps({**means, "steps": len(steady), "total": len(stats)}),
            )
        if a.mlp_graph:
            (counts,) = engine.collective_rpc("mlp_counts")
            print("MLP", json.dumps(counts), flush=True)
            if run >= 0 and counts["captures"] != counts["layers"]:
                raise RuntimeError("Not all dense MLPs were captured")
        if mixed_probe:
            (stats,) = engine.collective_rpc("mixed_graph_stats")
            print("MIXGRAPH", json.dumps(stats), flush=True)
        if a.first_distribution and run == 0:
            import numpy as np

            probs = [o.outputs[0].logprobs[0] for o in outputs]
            array = np.empty((a.batch, len(probs[0])), dtype=np.float32)
            for i, dist in enumerate(probs):
                if len(dist) != array.shape[1]:
                    raise ValueError("Incomplete vocabulary")
                array[i] = [dist[j].logprob for j in range(len(dist))]
                if (
                    array[i].argmax() != outputs[i].outputs[0].token_ids[0]
                    and array[i].max() != array[i, outputs[i].outputs[0].token_ids[0]]
                ):
                    raise ValueError("Greedy output mismatch")
            with a.first_distribution.open("xb") as handle:
                np.save(handle, array, allow_pickle=False)
        ids = [list(o.outputs[0].token_ids) for o in outputs]
        if a.prefix_log and run == 0:
            if any(x[:769] != y[:769] for x, y in zip(ids, reference, strict=True)):
                raise ValueError("Driver prefix mismatch")
            (trace,) = engine.collective_rpc("prefix_trace")
            print("PREFIX", json.dumps(trace), flush=True)
        if len(ids) != a.batch or any(len(row) != limit for row in ids):
            raise RuntimeError("Incomplete generation")
        print(
            "RESULT",
            json.dumps(
                {
                    "mode": a.mode,
                    "crossover_path": path,
                    "nd": native,
                    "batch": a.batch,
                    "length": a.length,
                    "mib": a.mib,
                    "run": run,
                    "tokens": limit,
                    "seconds": elapsed,
                    "tps": a.batch * limit / elapsed,
                    "ids": ids,
                    "interleave": a.interleave,
                    "chunk": a.chunk,
                    "graph_requested": a.graph,
                    "mlp_graph": a.mlp_graph,
                    "mixed_graph": a.mixed_graph,
                    "audit_state": a.audit_state,
                    "packed_bf16": a.packed_bf16,
                    "paged_graph": a.paged_graph,
                    "split_fia": a.split_fia
                    or (a.int8_split and path in (None, "fused")),
                    "int8_split": a.int8_split and path in (None, "fused"),
                    "fused_map": a.fused_map,
                    "bf16_chunk": a.bf16_chunk,
                    "chunk_graph": a.chunk_graph,
                    "fused_prefill": a.fused_prefill,
                    "distribution_probe": bool(a.first_distribution),
                    "prefix_probe": bool(a.prefix_log),
                    "timing": metrics(outputs) if a.metrics else None,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
