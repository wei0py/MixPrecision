#!/usr/bin/env bash
set -euo pipefail
export MIXKV_BACKEND=${MIXKV_BACKEND:-cuda} MIXKV_TP=${MIXKV_TP:-1}
export MODEL=${MODEL:-/models/qwen} DATA=${DATA:-/data/smoke.jsonl}
export OUT=${OUT:-${OUTPUT_DIR:-/output}} MODE=${MODE:-dual}
exec python3 -u "$(dirname "$0")/runner.py"
