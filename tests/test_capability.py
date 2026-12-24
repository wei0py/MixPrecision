import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import capability
from agent_baseline import PRECISIONS
from evaluate import POLICY_BITS, REQUESTED_CACHE, ModelHTTPError
from main import build_parser, main, parse_task_args


class CapabilityTest(unittest.TestCase):
    def test_mtp_arguments_resolve_model_and_logs_without_a_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = root / "downloaded_models" / "qwen"
            model.mkdir(parents=True)
            (model / "config.json").write_text('{"model_type": "qwen3_5"}')
            logs = root / "logs"
            argv = [
                "main.py", "--output-to-logs", "mode=capability", "runtime_source=image",
                f"omni_rl_data_zck={root}", "model_subpath=/downloaded_models/qwen",
                f"--LOG_DIR={logs}", "kv_cache_dtypes=auto,fp8_e4m3",
            ]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True), \
                    patch("main.dataset_path", side_effect=AssertionError("unexpected dataset access")), \
                    patch("capability.run", return_value=0) as run:
                self.assertEqual(main(), 0)

            args, command, selected_model, config, backend, output, logs_arg = run.call_args.args
            self.assertEqual(args.kv_cache_dtypes, ("auto", "fp8_e4m3"))
            self.assertEqual(command, ["vllm"])
            self.assertEqual(selected_model, model)
            self.assertEqual(config, {"model_type": "qwen3_5"})
            self.assertEqual(backend, "ascend")
            self.assertEqual(output, logs)
            self.assertEqual(logs_arg, logs)

    def test_modelarts_profile_selects_the_candidate_conda_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = root / "qwen"
            model.mkdir()
            (model / "config.json").write_text('{"model_type": "qwen3_5"}')
            argv = ["main.py", "--profile", "modelarts", "--mode", "capability", "--model-dir", str(model)]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {
                "MIXKV_MODELARTS_ROOT": str(root),
                "ASCEND_VISIBLE_DEVICES": "4,5",
                "ASCEND_RT_VISIBLE_DEVICES": "4,5",
            }, clear=True), patch("main.vllm_command", return_value=["candidate"]) as command, \
                    patch("capability.run", return_value=0) as run:
                self.assertEqual(main(), 0)
                self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", os.environ)
            self.assertEqual(command.call_args.args[0].name, "feilian910")
            self.assertEqual(run.call_args.args[-1], root / "mixkv" / "out-feilian-capability")

    def test_inventory_can_run_without_any_model_asset(self):
        with patch.object(sys, "argv", ["main.py", "mode=capability", "--inventory_only"]), \
                patch("main.model_path", side_effect=AssertionError("unexpected model access")), \
                patch("capability.run", return_value=0) as run:
            self.assertEqual(main(), 0)
        self.assertIsNone(run.call_args.args[2])

    def test_probe_checks_generation_and_exact_input_lengths(self):
        args, _ = parse_task_args(build_parser(), [
            "mode=capability", "probe_contexts=1024", "probe_serving=prefix",
        ])
        generated = []

        def request(url, *, payload, timeout):
            if url.endswith("/tokenize"):
                return {"tokens": [1] * 1300}
            self.assertEqual(payload["min_tokens"], 8)
            self.assertEqual(payload["max_tokens"], 8)
            self.assertFalse(payload["add_special_tokens"])
            size = len(payload["prompt"]) if isinstance(payload["prompt"], list) else 12
            generated.append(size)
            return {"usage": {"prompt_tokens": size, "completion_tokens": 8},
                    "choices": [{"finish_reason": "length"}]}

        row = {"probes": {}}
        with patch("capability.request_json", side_effect=request):
            capability.probe_requests(args, "http://127.0.0.1:8765/v1", "qwen", row)
        self.assertEqual(generated, [12, 131, 1024, 1024])
        self.assertEqual(row["status"], "decoded")
        self.assertEqual(row["probes"]["cross_block"]["prompt_tokens"], 131)

    def test_short_decode_failure_preserves_the_phase_and_error(self):
        args = SimpleNamespace(probe_block_size=128, probe_contexts=(), probe_timeout=1,
                               probe_output_tokens=8, probe_serving="eager")
        row = {"probes": {}}
        with patch("capability.request_json", side_effect=ModelHTTPError(500, "161002")):
            capability.probe_requests(args, "http://127.0.0.1:8765/v1", "qwen", row)
        self.assertEqual(row["status"], "short_failed")
        self.assertIn("161002", row["probes"]["short"]["error"])

    def test_startup_cache_announcement_does_not_verify_actual_int8(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "kv.log"
            log.write_text("Using int8_per_token_head data type to store kv cache\n"
                           "aclnnScatterPaKvCache failed 161002 EZ0021\n")
            row = capability.evidence(log)
            self.assertEqual(row["configured_kv_dtypes"], ["int8_per_token_head"])
            self.assertEqual(row["error_codes"], ["161002", "EZ0021"])
            self.assertIsNone(row["runtime_kv_dtype"])
            with log.open("a") as stream:
                stream.write("Ascend INT8 KV write via index_copy_: K/V=torch.int8/torch.int8\n"
                             "Ascend INT8 KV read via index_select and FIA TND: state=DecodeOnly, "
                             "K/V=torch.int8/torch.int8\n")
            self.assertEqual(capability.evidence(log)["runtime_kv_dtype"], "int8")

    def test_explicit_quantization_and_speculation_are_forwarded(self):
        args, _ = parse_task_args(build_parser(), [
            "mode=capability", "model_dtype=bfloat16", "max_model_len=4096", "quantization=fp8",
            'speculative_config={"method":"mtp","num_speculative_tokens":1}',
        ])
        args.gpu_memory_utilization = 0.5
        command = capability.serving_command(args, ["python", "-E", "vllm"], "/fake/model",
                                             "fp8_e4m3", 8765, "--language-model-only",
                                             {"model_type": "qwen3_5"})
        self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "fp8_e4m3")
        self.assertEqual(command[command.index("--quantization") + 1], "fp8")
        self.assertEqual(json.loads(command[command.index("--speculative-config") + 1])["method"], "mtp")
        self.assertIn("--language-model-only", command)
        self.assertIn("--no-enable-prefix-caching", command)
        self.assertNotIn("--block-size", command)

    def test_bfloat16_kv_alias_uses_auto_and_pinning_is_opt_in(self):
        args, _ = parse_task_args(build_parser(), ["mode=capability", "--probe-pin-block-size"])
        args.gpu_memory_utilization = 0.5
        command = capability.serving_command(args, ["vllm"], "/fake/model", "bfloat16", 8765, "", {})
        self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "auto")
        self.assertEqual(command[command.index("--block-size") + 1], "128")

    def test_startup_hint_prefers_the_last_engine_error(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "serve.log"
            log.write_text("INFO loading\nValueError: block size 128 is too small\n"
                           "EngineCore failed to start\n")
            self.assertIn("block size 128 is too small", capability.last_startup_hint(log))

    def test_agent_baseline_uses_explicit_fp8_format(self):
        args, _ = parse_task_args(build_parser(), [
            "mode=agent_baseline", "baseline_precisions=bf16,fp8_e4m3,fp8_per_token_head",
        ])
        for dtype in args.baseline_precisions[1:]:
            stage = PRECISIONS[dtype]
            self.assertEqual(POLICY_BITS[stage], dtype)
            self.assertEqual(REQUESTED_CACHE[stage], dtype)


if __name__ == "__main__":
    unittest.main()
