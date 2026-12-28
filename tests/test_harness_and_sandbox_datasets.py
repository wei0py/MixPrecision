"""Harness datasets must be sandbox-free; sandbox lane must stay blocked."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "dataset" / "harness"
SANDBOX = ROOT / "dataset" / "sandbox"
sys.path.insert(0, str(HARNESS))
from score import score_item  # noqa: E402


class HarnessDatasetTest(unittest.TestCase):
    def test_generator_matches_committed_files_and_marks_no_sandbox(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(HARNESS / "generate.py"), "--output-dir", directory],
                check=True,
            )
            generated = Path(directory)
            for name in (
                "ruler-niah.jsonl", "longbench-offline.jsonl",
                "bfcl-offline.jsonl", "tau2-retail-offline.jsonl", "manifest.json",
            ):
                self.assertEqual(
                    (generated / name).read_text(encoding="utf-8"),
                    (HARNESS / name).read_text(encoding="utf-8"),
                    name,
                )
        for name in ("ruler-niah.jsonl", "bfcl-offline.jsonl", "tau2-retail-offline.jsonl", "longbench-offline.jsonl"):
            for line in (HARNESS / name).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.assertIs(row["sandbox"], False)
                self.assertIn("id", row)
                self.assertIn("prompt", row)
                self.assertIn(row["kv_cache_precision"], {"bf16", "int8", "int4"})

    def test_offline_scorer_and_dry_run(self):
        ruler = json.loads((HARNESS / "ruler-niah.jsonl").read_text().splitlines()[0])
        self.assertTrue(score_item(ruler, ruler["expected"])["ok"])
        self.assertFalse(score_item(ruler, "WRONG")["ok"])
        bfcl = json.loads((HARNESS / "bfcl-offline.jsonl").read_text().splitlines()[0])
        payload = json.dumps(bfcl["expected_calls"][0])
        self.assertTrue(score_item(bfcl, payload)["ok"])
        missing = next(json.loads(line) for line in (HARNESS / "bfcl-offline.jsonl").read_text().splitlines()
                       if json.loads(line)["id"].endswith("missing"))
        self.assertTrue(score_item(missing, "NO_CALL")["ok"])
        self.assertFalse(score_item(missing, "")["ok"])
        self.assertFalse(score_item(missing, "I will not call a tool")["ok"])
        self.assertFalse(score_item(missing, "{not-json")["ok"])

        dry = subprocess.run(
            [sys.executable, str(HARNESS / "run_offline_eval.py"),
             "--dataset", str(HARNESS / "ruler-niah.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(dry.stdout)["count"], 6)
        self.assertIs(json.loads(dry.stdout)["sandbox"], False)
        self.assertEqual(json.loads(dry.stdout)["precisions"], {"bf16": 2, "int8": 2, "int4": 2})

        pi_dry = subprocess.run(
            [sys.executable, str(HARNESS / "run_pi_harness.py"),
             "--dataset", str(HARNESS / "ruler-niah.jsonl"), "--model", "unused", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(pi_dry.stdout)["count"], 6)
        self.assertEqual(json.loads(pi_dry.stdout)["agent"], "pi")

    def test_sandbox_lane_has_no_runnable_tasks(self):
        self.assertTrue((SANDBOX / "README.md").read_text(encoding="utf-8").startswith("# 沙箱赛道"))
        jsonl = list(SANDBOX.rglob("*.jsonl"))
        self.assertEqual(jsonl, [], jsonl)
        for fetch in SANDBOX.rglob("FETCH.md"):
            text = fetch.read_text(encoding="utf-8")
            self.assertIn("不能跑", text)
        names = {path.parent.name for path in SANDBOX.rglob("FETCH.md")}
        self.assertGreaterEqual(
            names,
            {"swe-bench-verified", "swe-bench-pro-v2", "terminal-bench", "appworld", "claw-eval", "webarena", "osworld"},
        )

    def test_eval_rejects_sandbox_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blocked.jsonl"
            path.write_text(json.dumps({"id": "swe-x", "sandbox": True, "prompt": "x"}) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(HARNESS / "run_offline_eval.py"),
                 "--dataset", str(path), "--model", "unused", "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("sandbox=true", proc.stderr.lower() + proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
