"""Time a fixed queue with the same requested KV budget across engines."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from run_context_bench import prompts_for


def precision(i, batch, interleave=False):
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


def install_probe(model):
    """Time CPU calls for the language stack. Do not synchronize the device."""
    from time import perf_counter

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
            start = perf_counter()

        def after(*unused):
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
    del model._mix_probe
    return stats


class BudgetWorker:
    def start_budget_probe(self):
        return install_probe(self.get_model())

    def stop_budget_probe(self):
        return remove_probe(self.get_model())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", required=True, choices=("bf16", "packed", "qdq", "fixed"))
    p.add_argument("--length", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--mib", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--metrics", action="store_true")
    p.add_argument("--interleave", action="store_true")
    p.add_argument(
        "--host-profile",
        action="store_true",
        help="Time module calls during short decode",
    )
    a = p.parse_args()
    if a.host_profile and (a.length != 320 or a.batch != 16 or a.tokens < 3):
        p.error(
            "Host profiling expects 16 requests of length 320 and at least 3 outputs"
        )
    if min(a.length, a.batch, a.mib, a.repeats, a.tokens) < 1 or a.batch % 4:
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
        {"worker_extension_cls": "run_budget.BudgetWorker"} if a.host_profile else {}
    )
    engine = LLM(
        **worker,
        model=a.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=max(2048, a.length + a.tokens),
        block_size=128,
        max_num_seqs=a.batch,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=a.mib << 20,
        disable_log_stats=not a.metrics,
        additional_config=config,
    )
    records = Path(__file__).with_name("mixed-3way.jsonl").read_text().splitlines()
    pool = engine.get_tokenizer().encode(
        "\n".join(json.loads(r)["prompt"] for r in records), add_special_tokens=False
    )
    for run in range(-1, a.repeats):
        limit = 4 if run < 0 else a.tokens
        prompts = prompts_for(pool, a.length, a.batch)
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=limit,
                min_tokens=limit,
                ignore_eos=True,
                extra_args={"kv_cache_precision": precision(i, a.batch, a.interleave)}
                if config
                else None,
            )
            for i in range(a.batch)
        ]
        profile = a.host_profile and run >= 0
        if profile:
            engine.collective_rpc("start_budget_probe")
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
                "HOST", json.dumps({**means, "steps": len(steady), "total": len(stats)})
            )
        ids = [list(o.outputs[0].token_ids) for o in outputs]
        if len(ids) != a.batch or any(len(row) != limit for row in ids):
            raise RuntimeError("Incomplete generation")
        print(
            "RESULT",
            json.dumps(
                {
                    "mode": a.mode,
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
                    "timing": metrics(outputs) if a.metrics else None,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
