"""CPU-only checks of KV load accounting, matched comparisons and the real CLI."""
import copy
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "dataset" / "mixkv-eval"
PERF = ROOT / "dataset" / "mixkv-perf"
sys.path.insert(0, str(EVAL))
import compare_kv as compare
import run_kv_eval as bench


class MetricsTest(unittest.TestCase):
    def test_missing_reset_and_multiple_engines(self):
        first = bench.snapshot('vllm:num_preemptions_total{engine="0"} 3\n'
                               'vllm:num_preemptions_total{engine="1"} 4\n'
                               'vllm:kv_cache_usage_perc{engine="0"} 0.78\n'
                               'vllm:kv_cache_usage_perc{engine="1"} 0.91\n'
                               'vllm:prefix_cache_hits_total 10\nvllm:prefix_cache_queries_total 20')
        end = dict(first, num_preemptions=9, prefix_cache_hits=13, prefix_cache_queries=24)
        result = bench.pressure([first, end])
        self.assertEqual(result["num_preemptions"], 2)
        self.assertEqual(result["prefix_hit_rate"], .75)
        self.assertEqual(result["kv_cache_usage_perc_peak"], .91)
        self.assertIsNone(bench.pressure([end, first])["num_preemptions"])
        self.assertIsNone(bench.pressure([{}, end])["num_preemptions"])
        self.assertIsNone(bench.pressure([{}, {}])["kv_cache_usage_perc_peak"])

    def test_dispatch_delay_failures_and_denominators(self):
        args = SimpleNamespace(policy="native", model="m", base_url="unused", timeout=1, ttft=2, tpot=.1)
        response = dict(ok=True, ttft_seconds=.5, tpot_seconds=.08, seconds=1, completion_tokens=5)
        with patch.object(bench, "chat", return_value=response), \
                patch.object(bench.time, "perf_counter", side_effect=[12, 13]):
            result = bench.send(args, {"id": 1, "arrival_s": .1}, 10)
        self.assertAlmostEqual(result["arrival_ttft_s"], 2.4)
        self.assertFalse(result["slo"])
        failed = dict(ok=False, slo=False, dispatch_delay_s=0)
        summary = bench.summary([failed, result, dict(result, slo=True)], 4)
        self.assertAlmostEqual(summary["slo_rate"], 1 / 3)
        self.assertEqual(summary["goodput_rps"], .25)
        self.assertEqual(summary["output_tok_s"], 2.5)
        self.assertIsNone(bench.summary([failed], 1)["tpot_p95_s"])

    def test_warmup_separate_reproducible_prefix_and_burst(self):
        case = dict(input=64, output=10, concurrency=4, rate=2, burst=2, count=4, prefix=32, warmup=1)
        rows = list(bench.workload(case, range(64), 9))
        self.assertEqual(rows, list(bench.workload(case, range(64), 9)))
        self.assertEqual([r["arrival_s"] for r in rows], [0, 0, 1, 1])
        tokens = [r["prompt_token_ids"] for r in rows]
        self.assertEqual(tokens[0][:32], tokens[1][:32])
        self.assertNotEqual(tokens[0][32:], tokens[1][32:])
        self.assertNotEqual(tokens[0][:32], next(bench.workload(case, range(64), 9, True))["prompt_token_ids"][:32])

    def test_task_deltas_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = [Path(directory) / name for name in ("a.json", "b.json")]
            tasks = [dict(id=1, difficulty="easy", completed=True, task_success=True, total_seconds=3),
                     dict(id=2, difficulty="hard", completed=True, task_success=False, total_seconds=1)]
            a.write_text(json.dumps({"local24_serial": {"results": tasks}}))
            tasks[0].update(completed=False, task_success=False, total_seconds=.1)
            tasks[1].update(task_success=True)
            b.write_text(json.dumps({"results": tasks[::-1]}))
            rows = compare.compare_tasks([a, b])
            self.assertEqual((rows[3]["lost"], rows[3]["gained"], rows[3]["both_ok"]), (1, 1, 0))
            self.assertAlmostEqual(rows[3]["mean_s"], .55)
            self.assertLess(compare.regression_bound(28, 0), -2)
            self.assertGreater(compare.regression_bound(150, 0), -2)
            self.assertAlmostEqual(compare.regression_bound(2, 1), -100 * .95 ** .5)
            b.write_text(json.dumps({"results": tasks[1:]}))
            with self.assertRaises(ValueError):
                compare.compare_tasks([a, b])
            b.write_text(json.dumps({"results": tasks * 2}))
            with self.assertRaises(ValueError):
                compare.compare_tasks([a, b])


class Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"vllm:num_preemptions_total 5\nvllm:kv_cache_usage_perc 0.42\n")

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/tokenize":
            self.wfile.write(json.dumps({"tokens": list(range(16))}).encode())
            return
        self.server.calls.append((self.path, payload))
        usage = {"prompt_tokens": len(payload["prompt"]) + self.server.offset, "completion_tokens": 2}
        for token in ("a", "b"):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"text": token}]}).encode() + b"\n\n")
        self.wfile.write(b"data: " + json.dumps({"usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")


class ClientTest(unittest.TestCase):
    def preview(self, *args):
        cmd = [sys.executable, str(EVAL / "run_kv_eval.py"), "--model", "8b", "--snapshot", "mock",
               "--hardware", "cpu", "--build", "test", "--config", "mock", "--tp", "1", "--tag", "B0",
               "--policy", "native", "--output", "unused.json", "--dry-run", "--concurrency", "1",
               "--max-model-len", "32768", *args]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_profile_lengths_and_default(self):
        for name, pairs in [
            (None, [(256, 128)]), ("sustained", [(4096, 4096)]),
            ("history", [(4096, 1024), (8192, 1024), (16384, 1024), (24576, 1024), (31744, 1024)]),
            ("generation", [(24576, 8192)]),
            ("extended64", [(64512, 1024), (57344, 8192)]),
        ]:
            extra = ["--profile", name] if name else []
            if name == "extended64":
                extra += ["--max-model-len", "65536"]
            result = self.preview(*extra)
            self.assertEqual(result.returncode, 0, result.stderr)
            cases = json.loads(result.stdout)["cases"]
            self.assertEqual([(c["input"], c["output"]) for c in cases], pairs)

    def test_reject_oversize_and_ambiguous_profile(self):
        for args in [("--profile", "extended64"), ("--profile", "history", "--max-model-len", "32767"),
                     ("--profile", "generation", "--output-tokens", "128"),
                     ("--profile", "history", "--contexts", "256"),
                     ("--profile", "history", "--prefix", "4096")]:
            self.assertEqual(self.preview(*args).returncode, 2)

    def test_two_arms_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Service) as server:
            server.calls, server.offset = [], 0
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            base = f"http://127.0.0.1:{server.server_port}"
            root = Path(directory)
            cmd = [sys.executable, str(EVAL / "run_kv_eval.py"), "--base-url", base, "--model", "8b",
                   "--snapshot", "mock", "--hardware", "cpu", "--build", "test", "--config", "mock",
                   "--tp", "1", "--max-model-len", "32", "--count", "2", "--contexts", "16",
                   "--output-tokens", "2", "--concurrency", "2", "--rates", "5,10", "--burst", "2"]
            def run(tag, policy, extra=()):
                return subprocess.run(cmd + ["--tag", tag, "--policy", policy, "--output",
                                      str(root / (tag + ".json")), *extra], capture_output=True, text=True)

            self.assertNotEqual(run("bad", "native", ["--contexts", "32"]).returncode, 0)
            self.assertEqual(run("dry", "native", ["--dry-run"]).returncode, 0)
            self.assertFalse(server.calls)
            for tag, policy in [("B0", "native"), ("B3", "int8")]:
                result = run(tag, policy)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(server.calls), 6)
                for path, payload in server.calls:
                    self.assertEqual(path, "/v1/completions")
                    self.assertEqual(len(payload["prompt"]), 16)
                    if tag == "B0":
                        self.assertNotIn("vllm_xargs", payload)
                    else:
                        self.assertEqual(payload["vllm_xargs"]["kv_cache_precision"], "int8")
                server.calls.clear()
            subprocess.run([sys.executable, str(EVAL / "compare_kv.py"), "engine", "B0.json",
                            "B3.json", "--output", "comparison"], cwd=root, check=True, capture_output=True)
            compared = json.loads((root / "comparison.json").read_text())
            self.assertEqual(len(compared["rows"]), 4)
            self.assertEqual(compared["capacity"][0]["highest tested pass rps"], 10)
            self.assertTrue((root / "comparison.md").is_file())
            ref = json.loads((root / "B0.json").read_text())
            for field in ("hardware", "snapshot", "tp", "ttft", "seed"):
                bad = copy.deepcopy(ref)
                bad["meta"][field] = "different"
                with self.assertRaises(ValueError):
                    compare.compare_engine([ref, bad])
            bad = copy.deepcopy(ref)
            bad["runs"][0]["workload_sha256"] = "oops"
            with self.assertRaises(ValueError):
                compare.compare_engine([ref, bad])
            server.offset = 1
            self.assertEqual(run("wrong", "native", ["--warmup", "0"]).returncode, 1)
            wrong = json.loads((root / "wrong.json").read_text())
            self.assertEqual(wrong["runs"][0]["summary"]["failed"], 2)
            self.assertIsNone(compare.compare_engine([wrong])[-1]["speed×"])


class SuiteSelectTest(unittest.TestCase):
    def run_suite(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "dataset" / "run_eval.py"), *args],
            capture_output=True, text=True,
        )

    def test_list_and_legacy_dry_run_keep_original_client(self):
        listed = self.run_suite("--list-suites")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertIn("legacy\tdataset/mixkv-perf/run_mixed_bench.py", listed.stdout)
        self.assertIn("kv-eval\tdataset/mixkv-eval/run_kv_eval.py", listed.stdout)
        legacy = self.run_suite(
            "--suite", "legacy", "--dataset", str(PERF / "mixed-50.jsonl"),
            "--model", "dummy", "--dry-run",
        )
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        payload = json.loads(legacy.stdout)
        self.assertEqual(payload["count"], 64)
        self.assertTrue((PERF / "run_mixed_bench.py").is_file())
        self.assertFalse((PERF / "run_kv_eval.py").exists())

    def test_kv_eval_suite_forwards_dry_run(self):
        result = self.run_suite(
            "--suite", "kv-eval", "--model", "8b", "--snapshot", "mock",
            "--hardware", "cpu", "--build", "test", "--config", "mock",
            "--tp", "1", "--tag", "B0", "--policy", "native",
            "--output", "unused.json", "--dry-run", "--concurrency", "1",
            "--max-model-len", "32768",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        cases = json.loads(result.stdout)["cases"]
        self.assertEqual([(c["input"], c["output"]) for c in cases], [(256, 128)])


class PrecisionPolicyTest(unittest.TestCase):
    def test_mixed75_and_mixed_assignment_contract(self):
        self.assertEqual([bench.precision_for_id("mixed75", i) for i in range(8)],
                         ["bf16", "int8", "int8", "int8", "bf16", "int8", "int8", "int8"])
        self.assertEqual([bench.precision_for_id("mixed", i) for i in range(8)],
                         ["bf16", "int8"] * 4)
        self.assertEqual(bench.precision_counts("mixed75", 16), {"bf16": 4, "int8": 12})
        self.assertEqual(bench.precision_counts("mixed75", 10), {"bf16": 3, "int8": 7})
        # Out-of-order IDs resolve by ID, not arrival order.
        self.assertEqual([bench.precision_for_id("mixed75", i) for i in [7, 4, 1, 0]],
                         ["int8", "bf16", "int8", "bf16"])
        self.assertEqual(bench.precision_for_id("native", 4), "native")
        self.assertEqual(bench.precision_for_id("bf16", 4), "bf16")
        self.assertEqual(bench.precision_for_id("int8", 4), "int8")
        self.assertEqual(bench.precision_digest("mixed75", range(8)),
                         bench.precision_digest("mixed75", list(range(8))))
        self.assertNotEqual(bench.precision_digest("mixed75", range(8)),
                            bench.precision_digest("mixed", range(8)))
        self.assertNotEqual(bench.precision_digest("mixed75", range(8)),
                            bench.precision_digest("mixed75", [0, 1, 2, 3, 4, 5, 6, 8]))

    def test_mixed75_send_payload_and_native_omits_field(self):
        seen = []

        def fake_chat(base_url, model, row, *, send_precision, timeout):
            seen.append((row["id"], row.get("kv_cache_precision"), send_precision))
            return dict(ok=True, ttft_seconds=.1, tpot_seconds=.05, seconds=.2, completion_tokens=2)

        with patch.object(bench, "chat", side_effect=fake_chat), \
                patch.object(bench.time, "perf_counter", return_value=1.0):
            for policy, rid in [("mixed75", 0), ("mixed75", 1), ("mixed75", 4), ("native", 0), ("mixed", 1)]:
                args = SimpleNamespace(policy=policy, model="m", base_url="u", timeout=1, ttft=2, tpot=.1)
                bench.send(args, {"id": rid, "arrival_s": None}, 0)
        self.assertEqual(seen, [
            (0, "bf16", True), (1, "int8", True), (4, "bf16", True),
            (0, "native", False), (1, "int8", True),
        ])

    def test_mixed75_dry_run_preview_matches_workload_shape(self):
        cmd = [sys.executable, str(EVAL / "run_kv_eval.py"), "--model", "m", "--snapshot", "s",
               "--hardware", "h", "--build", "b", "--config", "c", "--tp", "1", "--tag", "M75",
               "--policy", "mixed75", "--output", "unused.json", "--dry-run", "--concurrency", "8",
               "--count", "8", "--contexts", "16384", "--output-tokens", "1024", "--max-model-len", "17408"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["meta"]["policy"], "mixed75")
        self.assertEqual(data["precision_preview"][0]["precision_counts"], {"bf16": 2, "int8": 6})
        base_cmd = list(cmd)
        base_cmd[base_cmd.index("mixed75")] = "native"
        baseline = subprocess.run(base_cmd, capture_output=True, text=True)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        base_data = json.loads(baseline.stdout)
        self.assertEqual(data["cases"], base_data["cases"])
