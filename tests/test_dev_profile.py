"""Regression tests for the local development profile and older vLLM APIs."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import dev_profile
from evaluate import ModelHTTPError, infer
from main import build_parser, model_path


class DevProfileTest(unittest.TestCase):
    def test_defaults_use_single_bf16_and_preserve_explicit_tp(self):
        args = build_parser().parse_args(["--profile", "dev", "--tensor-parallel-size", "4"])
        conda_envs = Path("/opt/conda/envs")
        model_root = Path("/data/models")
        with patch.dict(os.environ, {
            "MIXKV_DEV_CONDA_ENVS": str(conda_envs),
            "MIXKV_DEV_MODEL_DIR": str(model_root),
        }, clear=True):
            dev_profile.apply_defaults(args)
            self.assertEqual(model_path(args, {}), model_root / "Qwen3.5-4B")
        self.assertEqual(args.mode, "agent-baseline")
        self.assertEqual(args.baseline_precisions, ["bf16"])
        self.assertEqual(args.backend, "ascend")
        self.assertEqual(args.tensor_parallel_size, 4)
        self.assertEqual(args.max_model_len, 32768)
        self.assertEqual(args.gpu_memory_utilization, 0.5)
        self.assertEqual(args.vllm_path, conda_envs / "feilian910")

    def test_direct_baseline_uses_known_4096_context(self):
        args = build_parser().parse_args(["--profile", "dev", "--mode", "baseline", "--evaluator", "direct"])
        with patch.dict(os.environ, {"MIXKV_DEV_CONDA_ENVS": "/opt/conda/envs"}, clear=True):
            dev_profile.apply_defaults(args)
        self.assertEqual(args.max_model_len, 4096)

    def test_copied_physical_mask_is_removed_for_eight_cards(self):
        physical = "4,5,6,7,8,9,10,11"
        env = {"ASCEND_VISIBLE_DEVICES": physical, "ASCEND_RT_VISIBLE_DEVICES": physical}
        self.assertEqual(dev_profile.configure_devices(env), "0,1,2,3,4,5,6,7")
        self.assertEqual(env["ASCEND_VISIBLE_DEVICES"], physical)
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", env)

    def test_logical_subset_is_preserved_and_physical_subset_is_translated(self):
        physical = "4,5,6,7,8,9,10,11"
        env = {"ASCEND_VISIBLE_DEVICES": physical, "ASCEND_RT_VISIBLE_DEVICES": "2,3"}
        self.assertEqual(dev_profile.configure_devices(env), "2,3")
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "2,3")
        env["ASCEND_RT_VISIBLE_DEVICES"] = "10,11"
        self.assertEqual(dev_profile.configure_devices(env), "6,7")
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "6,7")

    def test_unknown_device_count_is_not_assumed_to_be_two(self):
        self.assertEqual(dev_profile.configure_devices({}), "")
        env = {"ASCEND_VISIBLE_DEVICES": "all", "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5"}
        self.assertEqual(dev_profile.configure_devices(env), "0,1,2,3,4,5")


class DirectRequestTest(unittest.TestCase):
    def test_context_overflow_reduces_output_budget_on_same_endpoint(self):
        error = ModelHTTPError(400, "maximum context length is 4096 tokens. Your prompt contains 4092 input tokens.")
        response = {"choices": [{"message": {"content": "正常"}}]}
        with patch.dict(os.environ, {"MIXKV_PROFILE": "dev", "MIXKV_DISABLE_THINKING": "1"}):
            with patch("evaluate.request_json", side_effect=[error, response]) as request:
                result = infer({"prompt": "测试"}, api_base="http://127.0.0.1/v1", model="qwen")
        self.assertEqual(result["answer"], "正常")
        self.assertEqual(result["request_variant"], "chat_template")
        self.assertEqual(result["requested_max_tokens"], 4)
        self.assertEqual(request.call_args_list[0].kwargs["payload"]["max_tokens"], 32)
        self.assertEqual(request.call_args_list[1].kwargs["payload"]["max_tokens"], 4)
        self.assertEqual(request.call_args_list[0].args, request.call_args_list[1].args)

    def test_legacy_api_tries_nothink_then_plain_chat_then_completions(self):
        failures = [ModelHTTPError(400, "unsupported") for _ in range(3)]
        response = {"choices": [{"text": "正常"}]}
        with patch.dict(os.environ, {"MIXKV_PROFILE": "dev", "MIXKV_DISABLE_THINKING": "1"}):
            with patch("evaluate.request_json", side_effect=[*failures, response]) as request:
                result = infer({"prompt": "测试"}, api_base="http://127.0.0.1/v1", model="qwen")
        self.assertEqual(request.call_args_list[1].kwargs["payload"]["messages"][0]["content"], "测试\n/nothink")
        self.assertTrue(request.call_args.args[0].endswith("/v1/completions"))
        self.assertEqual(result["answer"], "正常")
        self.assertEqual(result["request_variant"], "completion")

    def test_non_dev_profile_does_not_retry_legacy_variants(self):
        with patch.dict(os.environ, {"MIXKV_PROFILE": "", "MIXKV_DISABLE_THINKING": "1"}):
            with patch("evaluate.request_json", side_effect=ModelHTTPError(400, "bad request")) as request:
                with self.assertRaisesRegex(ModelHTTPError, "bad request"):
                    infer({"prompt": "测试"}, api_base="http://127.0.0.1/v1", model="qwen")
        request.assert_called_once()
