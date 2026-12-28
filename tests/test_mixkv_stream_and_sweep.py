"""Mock upstream checks for MixKV stream accounting and batch sweep exits."""

from __future__ import annotations

import io
import json
import runpy
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "dataset" / "mixkv-perf"


def sse_payload(tokens: int, *, done: bool = True, error: str | None = None, truncate_after: int | None = None) -> bytes:
    chunks = [{"choices": [{"delta": {"role": "assistant"}}]}]
    for index in range(tokens):
        chunks.append({"choices": [{"delta": {"content": f"t{index}"}, "token_ids": [index]}]})
        if truncate_after is not None and index + 1 >= truncate_after:
            break
    if error:
        chunks.append({"error": error})
    elif truncate_after is None:
        chunks.append({"usage": {"completion_tokens": tokens, "prompt_tokens": 8}})
    body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
    if done and error is None and truncate_after is None:
        body += b"data: [DONE]\n\n"
    return body


class MockHandler(BaseHTTPRequestHandler):
    mode = "ok"
    tokens = 2

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        precision = ((payload.get("vllm_xargs") or {}).get("kv_cache_precision"))
        if self.mode == "int4-400" and precision == "int4":
            body = b'{"error":"int4 rejected"}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.mode == "truncate":
            body = sse_payload(self.tokens, done=False, truncate_after=1)
        elif self.mode == "sse-error":
            body = sse_payload(self.tokens, done=False, truncate_after=1, error="decode failed")
        else:
            body = sse_payload(int(payload.get("max_completion_tokens") or self.tokens))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class MixKVStreamAndSweepTest(unittest.TestCase):
    def start_server(self, mode: str, tokens: int = 2) -> tuple[ThreadingHTTPServer, str]:
        handler = type("Handler", (MockHandler,), {"mode": mode, "tokens": tokens})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        return server, f"http://{host}:{port}"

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

        incomplete_usage = b"".join(
            b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks[:3]
        ) + b"data: [DONE]\n\n"
        with patch.dict(chat.__globals__, {"urlopen": lambda *args, **kwargs: io.BytesIO(incomplete_usage)}):
            result = chat("http://test", "model", row, send_precision=True, timeout=1)
        self.assertFalse(result["ok"])
        self.assertIn("Incomplete stream", result["error"])

    def test_truncated_int8_and_int4_http_400_fail_the_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "rows.jsonl"
            dataset.write_text(
                "".join(
                    json.dumps({
                        "id": f"row-{index}",
                        "prompt": "hello",
                        "output_tokens": 2,
                        "kv_cache_precision": "int8",
                    }) + "\n"
                    for index in range(3)
                ),
                encoding="utf-8",
            )
            server, base = self.start_server("ok")
            try:
                complete = subprocess.run(
                    [sys.executable, str(PERF / "run_mixed_bench.py"),
                     "--dataset", str(dataset), "--base-url", base, "--model", "mock",
                     "--concurrency", "3", "--send-precision", "--precision-override", "int8"],
                    capture_output=True, text=True,
                )
                self.assertEqual(complete.returncode, 0, complete.stderr + complete.stdout)
                self.assertEqual(json.loads(complete.stdout)["ok"], 3)
            finally:
                server.shutdown()
                server.server_close()

            server, base = self.start_server("truncate")
            try:
                truncated = subprocess.run(
                    [sys.executable, str(PERF / "run_batch_sweep.py"),
                     "--dataset", str(dataset), "--base-url", base, "--model", "mock",
                     "--batch-sizes", "3", "--modes", "int8", "--send-precision",
                     "--output", str(Path(directory) / "truncated.json")],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(truncated.returncode, 0)
                report = json.loads((Path(directory) / "truncated.json").read_text(encoding="utf-8"))
                self.assertEqual(report["results"][0]["failed"], 3)
                self.assertEqual(report["results"][0]["ok"], 0)
            finally:
                server.shutdown()
                server.server_close()

            server, base = self.start_server("int4-400")
            try:
                rejected = subprocess.run(
                    [sys.executable, str(PERF / "run_batch_sweep.py"),
                     "--dataset", str(dataset), "--base-url", base, "--model", "mock",
                     "--batch-sizes", "3", "--modes", "int4", "--send-precision",
                     "--output", str(Path(directory) / "int4.json")],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(rejected.returncode, 0)
                report = json.loads((Path(directory) / "int4.json").read_text(encoding="utf-8"))
                self.assertEqual(report["results"][0]["failed"], 3)
                self.assertEqual(report["results"][0]["ok"], 0)
            finally:
                server.shutdown()
                server.server_close()

            server, base = self.start_server("sse-error")
            try:
                errored = subprocess.run(
                    [sys.executable, str(PERF / "run_mixed_bench.py"),
                     "--dataset", str(dataset), "--base-url", base, "--model", "mock",
                     "--concurrency", "3", "--send-precision", "--precision-override", "int8"],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(errored.returncode, 0)
                summary = json.loads(errored.stdout)
                self.assertEqual(summary["failed"], 3)
                self.assertTrue(summary["errors"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
