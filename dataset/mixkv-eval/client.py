"""Streaming client for the new KV evaluation suite.

This module is independent of dataset/mixkv-perf/run_mixed_bench.py so the
legacy engine client stays unchanged. Exact token IDs go to /v1/completions.
"""

from __future__ import annotations

import json
import time
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def chat(base_url: str, model: str, row: dict[str, Any], *, send_precision: bool, timeout: float) -> dict[str, Any]:
    expected_tokens = int(row.get("output_tokens") or 64)
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "min_tokens": expected_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    precision = row.get("kv_cache_precision")
    if send_precision and precision:
        payload["vllm_xargs"] = {"kv_cache_precision": precision}
    endpoint = "chat/completions"
    if "prompt_token_ids" in row:
        endpoint = "completions"
        payload.update(prompt=row["prompt_token_ids"], max_tokens=expected_tokens, add_special_tokens=False)
    else:
        payload.update(
            messages=[{"role": "user", "content": row["prompt"]}],
            max_completion_tokens=expected_tokens,
        )
    request = Request(
        f"{base_url.rstrip('/')}/v1/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token = None
    last_token = None
    done = False
    usage: dict[str, Any] = {}
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ValueError(str(chunk["error"]))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if choice.get("finish_reason") == "error":
                    raise ValueError("Stream finished with an error")
                if choice.get("token_ids") or choice.get("text") or delta.get("reasoning") or delta.get("content"):
                    last_token = time.perf_counter()
                    if first_token is None:
                        first_token = last_token
        tokens = usage.get("completion_tokens")
        if "prompt_token_ids" in row and usage.get("prompt_tokens") != len(row["prompt_token_ids"]):
            raise ValueError(f"Unexpected prompt length: {usage.get('prompt_tokens')}")
        if not done or tokens != expected_tokens or first_token is None or last_token is None:
            raise ValueError(f"Incomplete stream: expected {expected_tokens} tokens, got {tokens}")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        return {
            "id": row.get("id"),
            "ok": False,
            "status": error.code,
            "error": detail[:500],
            "kv_cache_precision": precision if send_precision else None,
        }
    except (URLError, TimeoutError, HTTPException, ValueError, KeyError, json.JSONDecodeError) as error:
        return {
            "id": row.get("id"),
            "ok": False,
            "status": None,
            "error": str(error)[:500],
            "kv_cache_precision": precision if send_precision else None,
        }
    ended = time.perf_counter()
    latency = ended - started
    ttft = first_token - started
    tpot = (last_token - first_token) / (tokens - 1) if tokens > 1 else None
    return {
        "id": row.get("id"),
        "ok": True,
        "status": 200,
        "seconds": round(latency, 6),
        "ttft_seconds": round(ttft, 6),
        "tpot_seconds": None if tpot is None else round(tpot, 6),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": tokens,
        "kv_cache_precision": precision if send_precision else None,
    }
