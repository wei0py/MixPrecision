"""Pi harness completion, scoring, and precision-label checks with mocks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "dataset" / "harness"
sys.path.insert(0, str(HARNESS))
from run_pi_harness import evaluate_row, pi_model_name  # noqa: E402
from score import score_item  # noqa: E402


FAKE_PI = r'''#!/usr/bin/env python3
import json, os, sys, urllib.request
from pathlib import Path

args = sys.argv[1:]
agent_dir = Path(args[args.index("--agent-dir") + 1])
model = args[args.index("--model") + 1]
prompt = args[-1]
models = json.loads((agent_dir / "models.json").read_text())["providers"]["mixkv"]["models"]
alias = model.split("/", 1)[-1]
entry = next(item for item in models if item["id"] == alias)
payload = {
    "model": alias,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0,
}
request = urllib.request.Request(
    entry["baseUrl"].rstrip("/") + "/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=10) as response:
    body = json.load(response)
text = body["choices"][0]["message"]["content"]
sys.stdout.write(os.environ.get("FAKE_PI_OUTPUT", text))
sys.stderr.write(os.environ.get("FAKE_PI_STDERR", ""))
sys.exit(int(os.environ.get("FAKE_PI_EXIT", "0")))
'''


class RecordingHandler(BaseHTTPRequestHandler):
    records: list[dict] = []

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.records.append(payload)
        body = json.dumps({
            "choices": [{"message": {"content": "NO_CALL"}}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PiHarnessTest(unittest.TestCase):
    def test_no_call_scoring_rejects_invalid_outputs(self):
        item = {"id": "missing", "score": "tool_calls", "expected_calls": []}
        self.assertTrue(score_item(item, "NO_CALL")["ok"])
        self.assertFalse(score_item(item, "")["ok"])
        self.assertFalse(score_item(item, "skip")["ok"])
        self.assertFalse(score_item(item, "{bad")["ok"])

    def test_nonzero_exit_with_correct_stdout_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "pi"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "sys.stdout.write('K7F2MX')\n"
                "sys.stderr.write('boom')\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            args = type("Args", (), {
                "precision_override": None,
                "send_precision": True,
                "agent_dir": Path(directory),
                "timeout": 5,
            })()
            row = {
                "id": "ruler-niah-01",
                "prompt": "Reply with only the tracking code.",
                "expected": "K7F2MX",
                "score": "exact",
                "kv_cache_precision": "bf16",
            }
            result = evaluate_row(args, row, str(fake), Path(directory) / "work")
            self.assertFalse(result["completed"])
            self.assertFalse(result["ok"])
            self.assertEqual(result["output"], "K7F2MX")
            self.assertIn("boom", result["stderr"])

    def test_timeout_and_empty_output_are_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            timeout_bin = Path(directory) / "pi-timeout"
            timeout_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, time\n"
                "sys.stdout.write('K7F2MX')\n"
                "sys.stdout.flush()\n"
                "time.sleep(5)\n",
                encoding="utf-8",
            )
            timeout_bin.chmod(0o755)
            empty_bin = Path(directory) / "pi-empty"
            empty_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "sys.stderr.write('no answer')\n",
                encoding="utf-8",
            )
            empty_bin.chmod(0o755)
            row = {
                "id": "ruler-niah-01",
                "prompt": "Reply with only the tracking code.",
                "expected": "K7F2MX",
                "score": "exact",
                "kv_cache_precision": "bf16",
            }
            timeout_args = type("Args", (), {
                "precision_override": None,
                "send_precision": True,
                "agent_dir": Path(directory),
                "timeout": 0.2,
            })()
            timed_out = evaluate_row(timeout_args, row, str(timeout_bin), Path(directory) / "work-timeout")
            self.assertFalse(timed_out["completed"])
            self.assertFalse(timed_out["ok"])
            self.assertEqual(timed_out["output"], "K7F2MX")
            empty_args = type("Args", (), {
                "precision_override": None,
                "send_precision": True,
                "agent_dir": Path(directory),
                "timeout": 5,
            })()
            empty = evaluate_row(empty_args, row, str(empty_bin), Path(directory) / "work-empty")
            self.assertFalse(empty["completed"])
            self.assertFalse(empty["ok"])
            self.assertEqual(empty["output"], "")
            self.assertIn("no answer", empty["stderr"])

    def test_precision_alias_proxy_and_report_label_match(self):
        records: list[dict] = []
        handler = type("Handler", (RecordingHandler,), {"records": records})
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        up_host, up_port = upstream.server_address
        proxy = subprocess.Popen(
            [sys.executable, str(HARNESS / "kv_precision_proxy.py"),
             "--listen", "127.0.0.1", "--port", "0",
             "--upstream", f"http://{up_host}:{up_port}",
             "--served-model", "served-model"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            listen = json.loads(proxy.stdout.readline())
            proxy_base = listen["listen"]
            with tempfile.TemporaryDirectory() as directory:
                fake = Path(directory) / "pi"
                fake.write_text(FAKE_PI, encoding="utf-8")
                fake.chmod(0o755)
                dataset = Path(directory) / "one.jsonl"
                dataset.write_text(json.dumps({
                    "id": "missing",
                    "sandbox": False,
                    "prompt": "Output NO_CALL.",
                    "score": "tool_calls",
                    "expected_calls": [],
                    "kv_cache_precision": "bf16",
                }) + "\n", encoding="utf-8")
                for precision in ("bf16", "int8", "int4", "auto"):
                    records.clear()
                    output = Path(directory) / f"{precision}.json"
                    proc = subprocess.run(
                        [sys.executable, str(HARNESS / "run_pi_harness.py"),
                         "--dataset", str(dataset), "--model", "served-model",
                         "--proxy-base", proxy_base, "--pi-bin", str(fake),
                         "--agent-dir", str(Path(directory) / f"agent-{precision}"),
                         "--work-dir", str(Path(directory) / f"work-{precision}"),
                         "--send-precision", "--precision-override", precision,
                         "--output", str(output)],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                    report = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(report["results"][0]["kv_cache_precision"], precision)
                    self.assertEqual(report["results"][0]["pi_model"], pi_model_name(precision))
                    self.assertEqual(records[0]["model"], "served-model")
                    self.assertEqual(records[0]["vllm_xargs"]["kv_cache_precision"], precision)
        finally:
            proxy.terminate()
            proxy.wait(timeout=5)
            if proxy.stdout:
                proxy.stdout.close()
            if proxy.stderr:
                proxy.stderr.close()
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
