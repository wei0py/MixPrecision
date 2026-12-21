import argparse
import json
import os
import shutil
import sys
from pathlib import Path


TARGET_DTYPES = {"int4_per_token_head", "int8_per_token_head"}


def check_environment(output_dir):
    report = {"python": sys.version.split()[0], "vllm_cli": shutil.which("vllm")}
    try:
        import torch

        report["cuda_build"] = torch.version.cuda
        report["visible_gpus"] = [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ]
        report["bf16_supported"] = bool(
            report["visible_gpus"] and torch.cuda.is_bf16_supported()
        )

        import vllm

        report["vllm_version"] = vllm.__version__
        from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

        dtypes = TritonAttentionBackend.supported_kv_cache_dtypes
        report["triton_kv_dtypes"] = sorted(dtypes)
        report["missing_kv_dtypes"] = sorted(TARGET_DTYPES.difference(dtypes))
        report["compatible"] = bool(
            report["cuda_build"] and report["bf16_supported"] and report["vllm_cli"]
            and not report["missing_kv_dtypes"]
        )
    except Exception as error:
        report["compatible"] = False
        report["error"] = f"{type(error).__name__}: {error}"

    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result, flush=True)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "env-check.json").write_text(result + "\n", encoding="utf-8")
    return 0 if report["compatible"] else 1


def main():
    parser = argparse.ArgumentParser(description="Run the dual-pool KV precision experiment")
    parser.add_argument("--mode", choices=("check", "4", "8", "dual"),
                        default=os.environ.get("MODE", "dual"))
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("MODEL", "/models/qwen"))
    parser.add_argument("--dataset", type=Path, default=os.environ.get("DATA", "/data/smoke.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("OUT"))
    args = parser.parse_args()
    if args.mode == "check":
        return check_environment(args.output_dir)

    if not (args.model_dir / "config.json").is_file():
        parser.error(f"模型目录中没有 config.json：{args.model_dir}")
    if not args.dataset.is_file():
        parser.error(f"找不到 JSONL 数据文件：{args.dataset}")

    run_script = str(Path(__file__).resolve().with_name("run.sh"))
    env = dict(os.environ, MODE=args.mode, MODEL=str(args.model_dir.resolve()),
               DATA=str(args.dataset.resolve()), OUT=str((args.output_dir or Path("/output")).resolve()))
    os.execve("/bin/bash", ["bash", run_script], env)


if __name__ == "__main__":
    raise SystemExit(main())
