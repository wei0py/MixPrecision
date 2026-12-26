"""Schema and generator checks for MixKV engine-performance datasets."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "dataset" / "mixkv-perf"


class MixKVPerfDatasetTest(unittest.TestCase):
    def test_committed_files_match_generator_and_mixed_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(PERF / "generate.py"), "--output-dir", directory],
                check=True,
            )
            generated = Path(directory)
            for name in (
                "custom-256.jsonl", "custom-1024.jsonl", "custom-2048.jsonl",
                "mixed-25.jsonl", "mixed-50.jsonl", "mixed-75.jsonl",
                "prefix-share.jsonl", "burst-schedule.jsonl", "sharegpt-like.json",
                "manifest.json",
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

        sharegpt = json.loads((PERF / "sharegpt-like.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sharegpt), 48)
        for item in sharegpt:
            speakers = [turn["from"] for turn in item["conversations"]]
            self.assertEqual(speakers[:2], ["human", "gpt"])

        custom = [json.loads(line) for line in (PERF / "custom-1024.jsonl").read_text().splitlines() if line]
        self.assertEqual(len(custom), 64)
        self.assertGreaterEqual(len(custom[0]["prompt"]), 1024)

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


if __name__ == "__main__":
    unittest.main()
