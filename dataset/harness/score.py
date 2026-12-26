"""Score no-sandbox harness tasks. Tool mocks stay in-process; no containers."""

from __future__ import annotations

import json
import re
from typing import Any


CALL_RE = re.compile(r"\{.*\}", re.S)


def parse_calls(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if stripped == "NO_CALL" or not stripped:
        return []
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        match = CALL_RE.search(stripped)
        if not match:
            return []
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    if isinstance(payload, dict) and "name" in payload:
        return [payload]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict) and "name" in item]
    return []


def calls_match(actual: list[dict[str, Any]], expected: list[dict[str, Any]]) -> bool:
    def key(call: dict[str, Any]) -> tuple:
        arguments = call.get("arguments") or {}
        return (call.get("name"), tuple(sorted((str(k), json.dumps(v, sort_keys=True)) for k, v in arguments.items())))

    return [key(call) for call in actual] == [key(call) for call in expected]


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().split())


def score_item(item: dict[str, Any], output: str) -> dict[str, Any]:
    method = item.get("score")
    if method == "exact":
        ok = normalize_answer(output) == normalize_answer(item["expected"])
        return {"id": item["id"], "ok": ok, "score": method, "output": output}
    if method == "tool_calls":
        actual = parse_calls(output)
        ok = calls_match(actual, item.get("expected_calls") or [])
        return {"id": item["id"], "ok": ok, "score": method, "output": output, "actual_calls": actual}
    raise ValueError(f"unsupported score method: {method}")
