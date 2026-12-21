import json
import math
import os
import statistics
import time
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


POLICY_BITS = {"4": 4, "8": 8, "baseline": 16}
REQUESTED_CACHE = {"4": "int4_per_token_head", "8": "int8_per_token_head",
                   "baseline": "auto", "route": "INT4 / INT8"}


def load_items(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        try:
            with ZipFile(path) as archive:
                members = [item for item in archive.infolist()
                           if not item.is_dir() and PurePosixPath(item.filename).name == "smoke.jsonl"]
                if len(members) != 1:
                    raise ValueError(f"{path} 中应恰好包含一个 smoke.jsonl")
                content = archive.read(members[0]).decode("utf-8-sig")
        except BadZipFile as error:
            raise ValueError(f"无效的 ZIP 数据集：{path}") from error
    else:
        content = path.read_text(encoding="utf-8-sig")

    items = []
    seen = set()
    for row_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or "id" not in item or not all(
                isinstance(item.get(field), str) for field in ("task", "risk", "prompt", "expected")
            ):
                raise ValueError("每行必须有 id、task、risk、prompt 和 expected")
        except ValueError as error:
            raise ValueError(f"{path} 第 {row_number} 行：{error}") from error
        if type(item["id"]) not in (str, int) or not str(item["id"]).strip() or item["id"] in seen:
            raise ValueError(f"第 {row_number} 行 id 重复或无效")
        seen.add(item["id"])
        if not item["prompt"].strip() or not item["expected"].strip():
            raise ValueError(f"第 {row_number} 行缺少输入或答案")
        items.append(item)
    if not items:
        raise ValueError(f"评测集为空：{path}")
    return items


def route(item):
    return 4 if item["risk"] == "low" and item["task"] == "classify" else 8


def infer(item, bits, *, disable_thinking=None):
    payload = dict(model="qwen", temperature=0, max_tokens=32,
                   messages=[dict(role="user", content=item["prompt"])])
    if disable_thinking is None:
        disable_thinking = os.environ.get("MIXKV_DISABLE_THINKING") == "1"
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        f"http://127.0.0.1:{8000 + bits}/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    seconds = time.perf_counter() - start
    choice = result["choices"][0]
    answer = (choice["message"].get("content") or "").strip()
    usage = result.get("usage") or {}
    return dict(id=item["id"], task=item["task"], bits=bits, answer=answer,
                expected=item["expected"], correct=answer == item["expected"],
                seconds=round(seconds, 4), finish_reason=choice.get("finish_reason"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"))


def summarize(results):
    times = sorted(item["seconds"] for item in results)
    correct = sum(item["correct"] for item in results)
    return {
        "samples": len(results),
        "correct": correct,
        "exact_match": correct / len(results),
        "median_seconds": round(statistics.median(times), 4),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "empty_answers": sum(not r["answer"] for r in results),
        "invalid_stops": sum(r["finish_reason"] != "stop" for r in results),
        "prompt_tokens_by_bits": {
            str(b): sum(r["prompt_tokens"] for r in results if r["bits"] == b)
            if all(r["prompt_tokens"] is not None for r in results if r["bits"] == b) else None
            for b in sorted({r["bits"] for r in results})
        },
        "length_stops": sum(item["finish_reason"] == "length" for item in results),
        "requests_by_bits": {
            str(bits): sum(item["bits"] == bits for item in results)
            for bits in sorted({item["bits"] for item in results})
        },
        "exact_match_by_task": {
            task: {
                "samples": sum(item["task"] == task for item in results),
                "correct": sum(item["task"] == task and item["correct"] for item in results),
            }
            for task in sorted({item["task"] for item in results})
        },
    }
