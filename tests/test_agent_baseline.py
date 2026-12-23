"""Tests for fixed-precision baseline scoring and stream observations."""

import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from agent import AgentFailure
from agent_baseline import compare, load_baseline_items, run_task, score
from evaluate import load_items
from model_trace import Completion, TaskTrace


DATA = Path(__file__).resolve().parents[1] / "dataset" / "agent-baseline.jsonl"


def row(identifier, repeat=1, status="completed", seconds=1, success=True):
    return {
        "id": identifier, "repeat": repeat, "status": status, "seconds": seconds,
        "answer_match": success, "task_success": success, "required_tool": None,
        "required_tool_ok": None, "tool_result_count": 0, "model_requests": [],
    }


class BaselineTest(unittest.TestCase):
    def test_dataset_balances_task_and_difficulty_and_keeps_tool_code_in_fixture(self):
        items = load_baseline_items(DATA)
        groups = Counter((item["task"], item["difficulty"]) for item in items)
        self.assertEqual(len(groups), 12)
        self.assertEqual(set(groups.values()), {2})
        for item in items:
            if item.get("required_tool"):
                self.assertNotIn(item["expected"], item["prompt"])
                self.assertIn(item["expected"], item["fixture"])

    def test_zip_selects_baseline_data_without_changing_legacy_smoke_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.zip"
            with ZipFile(dataset, "w") as archive:
                archive.write(DATA, "agent-baseline.jsonl")
                archive.write(DATA.with_name("smoke.jsonl"), "nested/smoke.jsonl")
            self.assertEqual(len(load_baseline_items(dataset)), 24)
            self.assertEqual(len(load_items(dataset)), 12)

    def test_timeouts_are_counted_and_usage_requires_complete_model_requests(self):
        success = row("answer", seconds=2)
        success["model_requests"] = [
            {"status": "completed", "seconds": 0.4, "prompt_tokens": 20, "completion_tokens": 5,
             "ttft_seconds": 0.1, "tpot_seconds": 0.05},
            {"status": "http_error", "seconds": 0.2},
        ]
        timeout = row("timeout", status="timeout", seconds=30, success=False)
        stats = score([success, timeout])
        self.assertEqual(stats["task_success_rate"], 0.5)
        self.assertEqual(stats["status_counts"], {"completed": 1, "timeout": 1})
        self.assertEqual(stats["task_latency_seconds"], {"count": 2, "p50": 16, "p95": 30})
        self.assertEqual(stats["completed_task_latency_seconds"]["p95"], 2)
        self.assertEqual(stats["model_request_errors"], 1)
        self.assertEqual(stats["model_requests_with_usage"], 1)
        self.assertEqual(stats["completion_tokens"], 5)

    def test_pairing_uses_sample_and_repeat_and_excludes_timeouts_from_latency(self):
        reference = [row("a", 1, seconds=2), row("a", 2, seconds=4), row("b")]
        candidate = [
            row("a", 2, status="timeout", seconds=30, success=False),
            row("a", 1, seconds=1), row("b", 2),
        ]
        paired = compare(reference, candidate)
        self.assertEqual(paired["paired_attempts"], 2)
        self.assertEqual(paired["task_success_delta_pp"], -50)
        self.assertEqual(paired["regressions"], 1)
        self.assertEqual(paired["completed_pairs"], 1)
        self.assertEqual(paired["median_task_latency_delta_seconds"], -1)

    def test_failed_agent_attempt_does_not_hide_following_success(self):
        item = {"id": "test", "task": "classify", "prompt": "任务", "expected": "正常"}

        class StubAgent:
            def __init__(self, directory):
                self.work_dir = Path(directory)
                self.fail = True

            def solve(self, *_args, **_kwargs):
                if self.fail:
                    raise AgentFailure("mock timeout", status="timeout")
                return {"answer": "正常"}

        class StubProxy:
            @contextmanager
            def task(self, item):
                trace = TaskTrace(item)
                trace.calls.append({"status": "completed", "seconds": 0.1})
                yield "http://127.0.0.1/v1", trace

        with tempfile.TemporaryDirectory() as directory:
            agent, proxy = StubAgent(directory), StubProxy()
            failed = run_task(agent, proxy, "model", item, 1)
            agent.fail = False
            succeeded = run_task(agent, proxy, "model", item, 2)
            self.assertEqual(failed["status"], "timeout")
            self.assertFalse(failed["task_success"])
            self.assertTrue(succeeded["task_success"])
            self.assertEqual(list(Path(directory).iterdir()), [])


class ModelTraceTest(unittest.TestCase):
    def test_stream_times_ignore_role_and_usage_chunks(self):
        with patch("model_trace.time.perf_counter", side_effect=[10.0, 10.2, 10.5, 10.6]):
            completion = Completion()
            completion.observe({"choices": [{"delta": {"role": "assistant"}}]})
            completion.observe({"choices": [{"delta": {"reasoning_content": "thinking"}}]})
            completion.observe({"choices": [{"delta": {"content": "answer"}}]})
            completion.observe({"usage": {"prompt_tokens": 11, "completion_tokens": 4}})
            completion.finish("completed")
            completion.record_timings()
        self.assertEqual(completion.record["ttft_seconds"], 0.2)
        self.assertEqual(completion.record["tpot_seconds"], 0.1)
        self.assertEqual(completion.record["seconds"], 0.6)

    def test_tool_evidence_requires_the_matching_tool_and_is_counted_once(self):
        trace = TaskTrace({"required_tool": "read_file", "expected": "C123456"})
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": "unrelated", "function": {"name": "other_tool"}},
                {"id": "read", "function": {"name": "read_file"}},
            ]},
            {"role": "tool", "tool_call_id": "unrelated", "content": "C123456"},
        ]
        trace.observe_tools(messages)
        self.assertFalse(trace.tool_verified)
        messages.append({"role": "tool", "tool_call_id": "read", "content": "设备校验码 C123456"})
        trace.observe_tools(messages)
        self.assertTrue(trace.tool_verified)
        self.assertEqual(len(trace.tool_results), 2)
