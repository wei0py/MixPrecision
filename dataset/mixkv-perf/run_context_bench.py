"""Single-device offline context sweep. Use one fresh process per mode and length."""

import argparse
import json
import time
from pathlib import Path

FORMATS = ("bf16", "int8", "int4")


def prompts_for(pool, length, count):
    if not pool:
        raise ValueError("Empty token pool")
    stride = 51
    size = length + stride * (count - 1)
    stream = pool * ((size + len(pool) - 1) // len(pool))
    return [{"prompt_token_ids": stream[i * stride:i * stride + length]} for i in range(count)]


def workloads(length):
    """Yield (input tokens, warmup batch, measured batch, repetitions)."""
    if length is None:
        return [(320, n, n, 3) for n in (4, 16, 32, 64)]
    return [(320, 16, 16, 1), (length, 2, 16, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, choices=(*FORMATS, "mixed", "qdq"))
    sweep = parser.add_mutually_exclusive_group(required=True)
    sweep.add_argument("--length", type=int, choices=(16384, 32768))
    sweep.add_argument("--short-sweep", action="store_true",
                       help="Run 320-token prompts at batches 4, 16, 32, 64 with three timed repeats.")
    parser.add_argument("--memory-utilization", type=float)
    args = parser.parse_args()
    if args.memory_utilization is None:
        args.memory_utilization = 0.5 if args.short_sweep else 0.82
    from vllm import LLM, SamplingParams

    config = {}
    if args.mode != "bf16":
        qdq = args.mode == "qdq"
        config["mixed_kv_cache_config"] = dict(
            enabled=True, trace=False, packed_pages=False, paged_qdq=qdq,
            optimize_decode=not qdq, fuse_decode_kv=not qdq, verify_fused_decode_kv=False,
        )
    engine = LLM(
        model=args.model, dtype="bfloat16", kv_cache_dtype="auto", enforce_eager=True,
        async_scheduling=False, enable_prefix_caching=False, tensor_parallel_size=1,
        max_model_len=2048 if args.short_sweep else args.length + 128,
        block_size=128, max_num_seqs=64 if args.short_sweep else 16,
        max_num_batched_tokens=8192, enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization, additional_config=config,
    )
    fixture = Path(__file__).with_name("mixed-3way.jsonl")
    records = fixture.read_text(encoding="utf-8").splitlines()
    text = "\n".join(json.loads(record)["prompt"] for record in records)
    pool = engine.get_tokenizer().encode(text, add_special_tokens=False)
    for length, warmup, batch, repeats in workloads(args.length):
        prompts = prompts_for(pool, length, batch)
        for count, limit in [(warmup, 4)] + [(batch, 64)] * repeats:
            params = []
            for i in range(count):
                precision = FORMATS[i % 3] if args.mode in ("mixed", "qdq") else args.mode
                extra = None if not config else {"kv_cache_precision": precision}
                params.append(SamplingParams(temperature=0, max_tokens=limit, min_tokens=limit,
                                             ignore_eos=True, extra_args=extra))
            start = time.perf_counter()
            outputs = engine.generate(prompts[:count], params, use_tqdm=False)
            seconds = time.perf_counter() - start
            if len(outputs) != count or any(len(o.outputs[0].token_ids) != limit for o in outputs):
                raise RuntimeError("Incomplete generation")
            print("RESULT", json.dumps(dict(mode=args.mode, n=length, count=count, limit=limit,
                                            seconds=seconds, tps=count * limit / seconds)), flush=True)


if __name__ == "__main__":
    main()
