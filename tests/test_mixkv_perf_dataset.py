"""Schema and generator checks for MixKV engine-performance datasets."""

import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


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

        overridden = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"), "--dataset", str(PERF / "mixed-50.jsonl"),
             "--model", "unused", "--dry-run", "--precision-override", "int4"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(overridden.stdout)["precisions"], {"int4": 64})

        sharegpt = subprocess.run(
            [sys.executable, str(PERF / "run_mixed_bench.py"),
             "--dataset", str(PERF / "sharegpt-like.json"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(sharegpt.stdout)["count"], 48)

    def test_stream_timing_and_incomplete_responses(self):
        namespace = runpy.run_path(str(PERF / "run_mixed_bench.py"))
        chat = namespace["chat"]
        clock = namespace["time"]
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning": "think"}}]},
            {"choices": [{"token_ids": [5], "delta": {}}]},
            {"usage": {"completion_tokens": 2, "prompt_tokens": 19}},
        ]
        stream = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        row = {"id": "probe", "prompt": "hello", "output_tokens": 2, "kv_cache_precision": "int4"}
        for ending, ok in ((b"data: [DONE]\n\n", True), (b"", False), (b'data: {"error": "decode failed"}\n\n', False)):
            with patch.dict(chat.__globals__, {"urlopen": lambda *args, **kwargs: io.BytesIO(stream + ending)}):
                with patch.object(clock, "perf_counter", side_effect=(0, 1, 3, 8)):
                    result = chat("http://test", "model", row, send_precision=True, timeout=1)
            self.assertEqual(result["ok"], ok)
            if ok:
                self.assertEqual(result["ttft_seconds"], 1)
                self.assertEqual(result["tpot_seconds"], 2)
                self.assertEqual(result["seconds"], 8)
                self.assertEqual(result["prompt_tokens"], 19)


if __name__ == "__main__":
    unittest.main()
