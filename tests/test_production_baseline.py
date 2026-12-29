"""Production Argument formats and device assignment."""

import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from main import baseline_device_list, build_parser, dataset_path, main, parse_task_args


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

    def test_selects_only_requested_asset_among_platform_dataset_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "agent-baseline.jsonl"
            data.touch()
            log = StringIO()
            with patch.dict(os.environ, {"metadata": "/opt/huawei/dataset/metadata"}, clear=True), \
                    redirect_stdout(log):
                args, assets = parse_task_args(build_parser(), [
                    "mode=agent_baseline", "dataset_asset_arg=data_dr", "--data_dr", directory,
                    "--archive=/opt/huawei/dataset/archive.zip", "sys_extra_flag",
                    "other_data", "/opt/huawei/dataset/other_data", "--metadata",
                ])
                self.assertEqual(dataset_path(args, assets), data)
            self.assertEqual(assets, {"data_dr": directory})
            self.assertIn("未使用的数据资产参数 archive, metadata, other_data", log.getvalue())

    def test_misspelled_option_is_still_rejected(self):
        error = StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
            parse_task_args(build_parser(), ["--dataset-asset-agr=/opt/huawei/dataset/data_dr"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("unrecognized arguments: --dataset-asset-agr", error.getvalue())

    def test_production_image_run_resolves_model_subpath_under_asset_mount(self):
        with tempfile.TemporaryDirectory() as directory:
            asset = Path(directory)
            model = asset / "downloaded_models" / "Qwen3.5-35B-A3B"
            model.mkdir(parents=True)
            (model / "config.json").write_text('{"model_type": "qwen3_5_moe"}', encoding="utf-8")
            argv = [
                "main.py", "mode=agent_baseline", "backend=ascend", "tensor_parallel_size=4",
                "baseline_precisions=bf16", "model_dtype=bfloat16", "max_model_len=32768",
                f"--omni_rl_data_zck={asset}", "--model_subpath=/downloaded_models/Qwen3.5-35B-A3B",
                "--runtime_source=image", "--data_dr=/opt/huawei/dataset/data_dr",
            ]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True), \
                    patch("main.os.execve") as launch:
                main()

            launch.assert_called_once()
            _, command, env = launch.call_args.args
            self.assertEqual(command[-1:], ["vllm"])
            self.assertEqual(env["MODEL"], str(model.resolve()))
            self.assertEqual(env["MIXKV_BASELINE_PRECISIONS"], "bf16")
            self.assertEqual(env["MIXKV_MODEL_DTYPE"], "bfloat16")

    def test_job_entry_uses_the_platform_log_directory_for_all_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type": "qwen3_5_moe"}', encoding="utf-8")
            log = root / "platform logs"
            output = root / "temporary output"
            argv = [
                "main.py", "--output-to-logs", "mode=agent_baseline", "backend=ascend",
                "baseline_precisions=bf16", f"model_dir={model}", f"output_dir={output}", f"--LOG_DIR={log}",
            ]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {"OUTPUT_DIR": str(output)}, clear=True), \
                    patch("main.os.execve") as launch:
                main()

            launch.assert_called_once()
            env = launch.call_args.args[2]
            self.assertEqual([env[key] for key in ("OUT", "OUTPUT_DIR", "LOG_DIR")], [str(log)] * 3)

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
