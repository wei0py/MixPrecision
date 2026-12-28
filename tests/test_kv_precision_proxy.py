"""Precision proxy must inject kv_cache_precision and rewrite the served model."""

import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "dataset" / "harness"
sys.path.insert(0, str(HARNESS))
import kv_precision_proxy as proxy  # noqa: E402


class KVPrecisionProxyTest(unittest.TestCase):
    def setUp(self):
        proxy.SERVED_MODEL = "qwen35-4b"

    def test_split_precision_prefix(self):
        precision, rest = proxy.split_precision("/int4/v1/chat/completions")
        self.assertEqual(precision, "int4")
        self.assertEqual(rest, "/v1/chat/completions")
        precision, rest = proxy.split_precision("/auto/v1/chat/completions")
        self.assertEqual(precision, "auto")
        self.assertEqual(rest, "/v1/chat/completions")

    def test_inject_precision_and_rewrite_model(self):
        body = json.dumps({"model": "mixkv-int8", "messages": []}).encode()
        payload = json.loads(proxy.inject_precision(body, "int8"))
        self.assertEqual(payload["model"], "qwen35-4b")
        self.assertEqual(payload["vllm_xargs"]["kv_cache_precision"], "int8")
        self.assertEqual(payload["chat_template_kwargs"]["enable_thinking"], False)


if __name__ == "__main__":
    unittest.main()
