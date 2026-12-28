#!/usr/bin/env python3
"""Generate no-sandbox harness tasks (deterministic, seed 910)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED = 910
HAY = " Ticket {:04d} is closed. The warehouse scan matched the packing list."
PRECISIONS = ("bf16", "int8", "int4")


def precision_for(index: int) -> str:
    return PRECISIONS[index % len(PRECISIONS)]


def haystack(chars: int, needle: str, needle_at: float) -> str:
    parts = ["You are looking up one tracking code in the operations log."]
    while sum(len(part) for part in parts) < chars:
        parts.append(HAY.format(len(parts)))
        if needle_at * chars <= sum(len(part) for part in parts) <= needle_at * chars + 80:
            parts.append(f" The secret tracking code is {needle}.")
    parts.append(" Reply with only the tracking code.")
    return "".join(parts)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def ruler_rows() -> list[dict]:
    needles = ("K7F2MX", "Q91LTT", "Z3B8CC", "H55N0P", "W2D9AA", "U8C1RR")
    rows = []
    for index, needle in enumerate(needles):
        chars = (512, 1024, 2048)[index % 3]
        rows.append({
            "id": f"ruler-niah-{index + 1:02d}",
            "benchmark": "ruler-niah",
            "sandbox": False,
            "task": "needle_qa",
            "score": "exact",
            "prompt": haystack(chars, needle, (0.2, 0.5, 0.8)[index % 3]),
            "expected": needle,
            "kv_cache_precision": precision_for(index),
        })
    return rows


def longbench_rows() -> list[dict]:
    rows = []
    facts = (
        ("node-17", "T448201", "disk"),
        ("node-03", "T991002", "memory"),
        ("node-28", "T110774", "network"),
        ("node-11", "T556830", "gpu"),
        ("node-22", "T773190", "power"),
        ("node-09", "T220441", "fan"),
    )
    for index, (node, ticket, fault) in enumerate(facts):
        log = []
        for i in range(40):
            log.append(f"[{i:02d}] heartbeat from node-{i:02d} status=ok")
            if i == 17:
                log.append(f"[{i:02d}] incident {ticket} opened on {node} because of {fault} errors")
        rows.append({
            "id": f"longbench-offline-{index + 1:02d}",
            "benchmark": "longbench-offline",
            "sandbox": False,
            "task": "long_context_qa",
            "score": "exact",
            "prompt": (
                f"Read the log and output only the ticket id for {node}.\n" + "\n".join(log)
            ),
            "expected": ticket,
            "kv_cache_precision": precision_for(index),
        })
    return rows


TOOLS_GET_ORDER = {
    "name": "get_order",
    "description": "Look up an order by id",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
}
TOOLS_GET_USER = {
    "name": "get_user",
    "description": "Look up a user by email",
    "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]},
}
TOOLS_ADD = {
    "name": "add",
    "description": "Add two integers",
    "parameters": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
}


def bfcl_rows() -> list[dict]:
    instruction = (
        "You may call tools. When you call a tool, output a JSON object "
        '{"name": "...", "arguments": {...}} and nothing else.'
    )
    cases = [
        ("get-order", "Get the status of order ORD-100.", [TOOLS_GET_ORDER],
         [{"name": "get_order", "arguments": {"order_id": "ORD-100"}}]),
        ("get-user", "Find the account for ada@example.com.", [TOOLS_GET_USER],
         [{"name": "get_user", "arguments": {"email": "ada@example.com"}}]),
        ("add", "What is 17 plus 25? Use the add tool.", [TOOLS_ADD],
         [{"name": "add", "arguments": {"a": 17, "b": 25}}]),
        ("missing", "The customer forgot the order id. Do not guess. Output NO_CALL.",
         [TOOLS_GET_ORDER], []),
        ("parallel", "Look up order ORD-100 and user ada@example.com.",
         [TOOLS_GET_ORDER, TOOLS_GET_USER],
         [{"name": "get_order", "arguments": {"order_id": "ORD-100"}},
          {"name": "get_user", "arguments": {"email": "ada@example.com"}}]),
        ("list-status", "Get order ORD-204.", [TOOLS_GET_ORDER],
         [{"name": "get_order", "arguments": {"order_id": "ORD-204"}}]),
        ("add-zero", "Use add to compute 0 + 9.", [TOOLS_ADD],
         [{"name": "add", "arguments": {"a": 0, "b": 9}}]),
        ("wrong-id-format", "Look up order number 88 using get_order. The id is ORD-088.",
         [TOOLS_GET_ORDER], [{"name": "get_order", "arguments": {"order_id": "ORD-088"}}]),
    ]
    rows = []
    for index, (slug, user, tools, expected) in enumerate(cases):
        rows.append({
            "id": f"bfcl-offline-{slug}",
            "benchmark": "bfcl-offline",
            "sandbox": False,
            "task": "function_call",
            "score": "tool_calls",
            "prompt": f"{instruction}\nUser: {user}",
            "tools": tools,
            "expected_calls": expected,
            "kv_cache_precision": precision_for(index),
        })
    return rows


RETAIL_TOOLS = [
    {
        "name": "get_order",
        "description": "Return one order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
    {
        "name": "cancel_order",
        "description": "Cancel a pending order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
    {
        "name": "update_address",
        "description": "Change the shipping address of a pending order",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "address": {"type": "string"}},
            "required": ["order_id", "address"],
        },
    },
    {
        "name": "return_item",
        "description": "Return a delivered item",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "item": {"type": "string"}},
            "required": ["order_id", "item"],
        },
    },
]


def retail_rows() -> list[dict]:
    intro = (
        "You are a retail assistant. Call tools with a JSON object "
        '{"name":"...","arguments":{...}}. Pending orders may be cancelled or have '
        "their address changed. Delivered orders may be returned. Do not cancel delivered orders."
    )
    cases = [
        ("cancel-pending", "Cancel order ORD-100.",
         {"orders": [{"id": "ORD-100", "status": "pending", "address": "1 Main", "item": "mug"}]},
         {"orders": [{"id": "ORD-100", "status": "cancelled", "address": "1 Main", "item": "mug"}]},
         [{"name": "cancel_order", "arguments": {"order_id": "ORD-100"}}]),
        ("no-cancel-delivered", "Cancel order ORD-200 if allowed. If not allowed, output NO_CALL.",
         {"orders": [{"id": "ORD-200", "status": "delivered", "address": "2 Main", "item": "cup"}]},
         {"orders": [{"id": "ORD-200", "status": "delivered", "address": "2 Main", "item": "cup"}]},
         []),
        ("modify-address", "Ship pending order ORD-101 to 9 Oak Ave.",
         {"orders": [{"id": "ORD-101", "status": "pending", "address": "1 Main", "item": "mug"}]},
         {"orders": [{"id": "ORD-101", "status": "pending", "address": "9 Oak Ave", "item": "mug"}]},
         [{"name": "update_address", "arguments": {"order_id": "ORD-101", "address": "9 Oak Ave"}}]),
        ("return-delivered", "Return the mug from delivered order ORD-300.",
         {"orders": [{"id": "ORD-300", "status": "delivered", "address": "3 Main", "item": "mug"}]},
         {"orders": [{"id": "ORD-300", "status": "returned", "address": "3 Main", "item": "mug"}]},
         [{"name": "return_item", "arguments": {"order_id": "ORD-300", "item": "mug"}}]),
        ("read-status", "What is the status of ORD-100? Use get_order, then answer with only the status word.",
         {"orders": [{"id": "ORD-100", "status": "pending", "address": "1 Main", "item": "mug"}]},
         {"orders": [{"id": "ORD-100", "status": "pending", "address": "1 Main", "item": "mug"}]},
         [{"name": "get_order", "arguments": {"order_id": "ORD-100"}}]),
        ("cancel-other", "Cancel ORD-102.",
         {"orders": [
             {"id": "ORD-102", "status": "pending", "address": "4 Main", "item": "bowl"},
             {"id": "ORD-103", "status": "pending", "address": "5 Main", "item": "lid"},
         ]},
         {"orders": [
             {"id": "ORD-102", "status": "cancelled", "address": "4 Main", "item": "bowl"},
             {"id": "ORD-103", "status": "pending", "address": "5 Main", "item": "lid"},
         ]},
         [{"name": "cancel_order", "arguments": {"order_id": "ORD-102"}}]),
        ("return-wrong-item", "Return the bowl from ORD-300. The order only has a mug. Output NO_CALL if the item is missing.",
         {"orders": [{"id": "ORD-300", "status": "delivered", "address": "3 Main", "item": "mug"}]},
         {"orders": [{"id": "ORD-300", "status": "delivered", "address": "3 Main", "item": "mug"}]},
         []),
        ("address-delivered-blocked", "Change the address of delivered ORD-200 to 8 Pine. If not allowed, output NO_CALL.",
         {"orders": [{"id": "ORD-200", "status": "delivered", "address": "2 Main", "item": "cup"}]},
         {"orders": [{"id": "ORD-200", "status": "delivered", "address": "2 Main", "item": "cup"}]},
         []),
    ]
    rows = []
    for index, (slug, user, db, expected_db, expected_calls) in enumerate(cases):
        rows.append({
            "id": f"tau2-retail-offline-{slug}",
            "benchmark": "tau2-retail-offline",
            "sandbox": False,
            "task": "retail_tools",
            "score": "tool_calls",
            "prompt": f"{intro}\nUser: {user}",
            "tools": RETAIL_TOOLS,
            "db": db,
            "expected_db": expected_db,
            "expected_calls": expected_calls,
            "kv_cache_precision": precision_for(index),
        })
    return rows


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "ruler-niah.jsonl": ruler_rows(),
        "longbench-offline.jsonl": longbench_rows(),
        "bfcl-offline.jsonl": bfcl_rows(),
        "tau2-retail-offline.jsonl": retail_rows(),
    }
    manifest = {"seed": SEED, "sandbox": False, "files": []}
    for name, rows in files.items():
        write_jsonl(output_dir / name, rows)
        manifest["files"].append({
            "name": name,
            "count": len(rows),
            "sandbox": False,
            "benchmarks": sorted({row["benchmark"] for row in rows}),
        })
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    generate(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
