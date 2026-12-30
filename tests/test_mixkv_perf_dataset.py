"""Schema and generator checks for MixKV engine-performance datasets."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "dataset" / "mixkv-perf"


class MixKVPerfDatasetTest(unittest.TestCase):
    def test_short_sweep_and_original_schedule(self):
        workloads = runpy.run_path(str(PERF / "run_context_bench.py"))["workloads"]
        self.assertEqual(workloads(None), [(320, n, n, 3) for n in (4, 16, 32, 64)])
        for length in (16384, 32768):
            self.assertEqual(workloads(length), [(320, 16, 16, 1), (length, 2, 16, 1)])

    def test_context_windows_repeat_tokens_and_shift_each_request(self):
        prompts_for = runpy.run_path(str(PERF / "run_context_bench.py"))["prompts_for"]
        pool = list(range(100))
        for length in (320, 16384, 32768):
            batch = prompts_for(pool, length, 16)
            self.assertEqual(len(batch), 16)
            for i, row in enumerate(batch):
                tokens = row["prompt_token_ids"]
                self.assertEqual(len(tokens), length)
                self.assertEqual(tokens[0], (51 * i) % len(pool))
                self.assertEqual(tokens[-1], (51 * i + length - 1) % len(pool))
        with self.assertRaises(ValueError):
            prompts_for([], 320, 16)

    def test_committed_files_match_generator_and_mixed_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(PERF / "generate.py"), "--output-dir", directory],
                check=True,
            )
            generated = Path(directory)
            for name in (
                "custom-256.jsonl", "custom-1024.jsonl", "custom-2048.jsonl",
                "mixed-25.jsonl", "mixed-50.jsonl", "mixed-75.jsonl", "mixed-3way.jsonl",
                "prefix-share.jsonl", "burst-schedule.jsonl", "burst-schedule-3way.jsonl",
                "sharegpt-like.json", "manifest.json",
            ):
                self.assertEqual(
                    (generated / name).read_text(encoding="utf-8"),
                    (PERF / name).read_text(encoding="utf-8"),
                    name,
                )

        mixed = [json.loads(line) for line in (PERF / "mixed-50.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(mixed), 64)
        self.assertEqual(sum(row["kv_cache_precision"] == "int8" for row in mixed), 32)
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in mixed), 32)
        self.assertTrue(all("prompt" in row and "output_tokens" in row for row in mixed))
        window = [row["kv_cache_precision"] for row in mixed[:4]]
        self.assertIn("bf16", window)
        self.assertIn("int8", window)
        self.assertNotEqual(mixed[0]["kv_cache_precision"], mixed[1]["kv_cache_precision"])

        three = [json.loads(line) for line in (PERF / "mixed-3way.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(three), 63)
        self.assertEqual({row["kv_cache_precision"] for row in three}, {"bf16", "int8", "int4"})
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in three), 21)
        self.assertEqual([row["kv_cache_precision"] for row in three[:3]], ["bf16", "int8", "int4"])

        sharegpt = json.loads((PERF / "sharegpt-like.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sharegpt), 48)
        for item in sharegpt:
            speakers = [turn["from"] for turn in item["conversations"]]
            self.assertEqual(speakers[:2], ["human", "gpt"])

        custom = [json.loads(line) for line in (PERF / "custom-1024.jsonl").read_text().splitlines() if line]
        self.assertEqual(len(custom), 64)
        self.assertGreaterEqual(len(custom[0]["prompt"]), 1024)

        burst = [json.loads(line) for line in (PERF / "burst-schedule.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(burst), 64)
        self.assertEqual(sum(row["kv_cache_precision"] == "bf16" for row in burst), 32)
        self.assertEqual(sum(row["kv_cache_precision"] == "int8" for row in burst), 32)
        self.assertEqual([row["kv_cache_precision"] for row in burst[:4]], ["bf16", "int8", "bf16", "int8"])

        burst_3way = [json.loads(line) for line in (PERF / "burst-schedule-3way.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(burst_3way), 63)
        self.assertEqual([row["kv_cache_precision"] for row in burst_3way[:3]], ["bf16", "int8", "int4"])

    def test_runner_dry_run_loads_sharegpt_and_mixed_files(self):
        mixed = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "mixed-50.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        mixed_report = json.loads(mixed.stdout)
        self.assertEqual(mixed_report["count"], 64)
        self.assertEqual(mixed_report["precisions"], {"bf16": 32, "int8": 32})

        sharegpt = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "sharegpt-like.json"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(sharegpt.stdout)["count"], 48)

        three = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(three.stdout)["precisions"], {"bf16": 21, "int8": 21, "int4": 21})

        overridden = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"), "--dataset", str(PERF / "mixed-50.jsonl"),
             "--model", "unused", "--dry-run", "--precision-override", "int4"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(overridden.stdout)["precisions"], {"int4": 64})

    def test_batch_sweep_dry_run_lists_batch_sizes_and_modes(self):
        sweep = subprocess.run(
            [sys.executable, str(PERF / "run_batch_sweep.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused",
             "--modes", "bf16,int8,int4,mixed", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(sweep.stdout)
        self.assertEqual(report["batch_sizes"], [1, 2, 4, 8, 16, 24, 32])
        self.assertEqual(report["modes"], ["bf16", "int8", "int4", "mixed"])

        high = subprocess.run(
            [sys.executable, str(PERF / "run_batch_sweep.py"),
             "--dataset", str(PERF / "mixed-3way.jsonl"), "--model", "unused",
             "--batch-sizes", "24,32", "--modes", "bf16,int8", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(high.stdout)["batch_sizes"], [24, 32])


if __name__ == "__main__":
    unittest.main()
