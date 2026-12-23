"""Production Argument formats and device assignment."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from main import baseline_device_list, build_parser, parse_task_args


class ProductionArgumentTest(unittest.TestCase):
    def test_key_value_arguments_preserve_asset_keys_and_path_values(self):
        args, assets = parse_task_args(build_parser(), [
            "mode=agent_baseline", "tensor_parallel_size=4", "baseline_parallelism=2",
            "baseline_precisions=fp16,int8,int4", "model_dtype=float16",
            "model_asset_arg=local_model_asset", "local_model_asset=/models/Qwen3.5-35B-A3B",
            "vllm_path=/opt/bin/feilian-vllm", "sys_task_type=train",
        ])
        self.assertEqual(args.mode, "agent-baseline")
        self.assertEqual(args.model_dtype, "float16")
        self.assertEqual(args.tensor_parallel_size, 4)
        self.assertEqual(args.baseline_parallelism, 2)
        self.assertEqual(args.baseline_precisions, ["fp16", "int8", "int4"])
        self.assertEqual(args.vllm_path, Path("/opt/bin/feilian-vllm"))
        self.assertEqual(assets, {"local_model_asset": "/models/Qwen3.5-35B-A3B"})

    def test_underscore_options_and_old_hyphenated_options_can_be_mixed(self):
        args, _ = parse_task_args(build_parser(), [
            "--mode", "agent_baseline", "--baseline_precisions=fp16,int8,int4",
            "--tensor-parallel-size", "4", "--model_dir", "/models/Qwen3.5-35B-A3B",
        ])
        self.assertEqual(args.mode, "agent-baseline")
        self.assertEqual(args.baseline_precisions, ["fp16", "int8", "int4"])
        self.assertEqual(args.tensor_parallel_size, 4)
        self.assertEqual(args.model_dir, Path("/models/Qwen3.5-35B-A3B"))

    def test_parallel_tp4_uses_eight_platform_cards(self):
        args, _ = parse_task_args(build_parser(), [
            "tensor_parallel_size=4", "baseline_parallelism=2", "baseline_precisions=fp16,int8,int4",
        ])
        physical = "4,5,6,7,8,9,10,11"
        with patch.dict(os.environ, {"ASCEND_VISIBLE_DEVICES": physical}, clear=True):
            self.assertEqual(baseline_device_list(args, "ascend", ""), "0,1,2,3,4,5,6,7")
            self.assertEqual(os.environ["ASCEND_VISIBLE_DEVICES"], physical)
            args.baseline_parallelism = 3
            with self.assertRaisesRegex(ValueError, "需要 12 张卡"):
                baseline_device_list(args, "ascend", "")

    def test_explicit_cards_are_checked_against_platform_allocation(self):
        args, _ = parse_task_args(build_parser(), [
            "tensor_parallel_size=4", "baseline_parallelism=2", "baseline_precisions=fp16,int8,int4",
            "npu_devices=0,1,2,3,4,5,6,7",
        ])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(baseline_device_list(args, "ascend", ""), "0,1,2,3,4,5,6,7")
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3"}, clear=True):
            with self.assertRaisesRegex(ValueError, "已分配的逻辑 NPU 子集"):
                baseline_device_list(args, "ascend", "")
