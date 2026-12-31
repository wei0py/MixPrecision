"""Measure the built-in BF16 decode graph with the run_capacity queue."""

import argparse
import json
import time
from pathlib import Path

from capacity_order import generate_ordered
from run_budget import metrics, prompts_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--length", type=int, choices=(16384, 32768), required=True)
    parser.add_argument("--batch", type=int, choices=(8, 16, 24, 32), required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    n, b, t = args.length, args.batch, args.tokens
    order = 4 if (n, b) == (32768, 32) else 0
    engine = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        async_scheduling=True,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=n + t,
        block_size=128,
        max_num_seqs=32,
        max_num_batched_tokens=n // 2,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=13312 << 20,
        disable_log_stats=False,
    )
    records = Path(__file__).with_name("mixed-3way.jsonl").read_text().splitlines()
    pool = engine.get_tokenizer().encode(
        "\n".join(json.loads(r)["prompt"] for r in records), add_special_tokens=False
    )
    for run in [-1, -2, -3, 0, 1, 2, 3]:
        limit = 4 if run == -1 else t
        prompts = prompts_for(pool, n, b)
        params = [
            SamplingParams(
                temperature=0, max_tokens=limit, min_tokens=limit, ignore_eos=True
            )
            for _ in range(b)
        ]
        start = time.perf_counter()
        out = generate_ordered(engine, prompts, params, order)
        elapsed = time.perf_counter() - start
        ids = [list(o.outputs[0].token_ids) for o in out]
        if len(ids) != b or any(len(x) != limit for x in ids):
            raise RuntimeError("Incomplete native BF16 run")
        print(
            "NATIVE",
            json.dumps(
                dict(
                    run=run,
                    length=n,
                    batch=b,
                    tokens=limit,
                    balance_order=order,
                    seconds=elapsed,
                    ids=ids,
                    **metrics(out),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
