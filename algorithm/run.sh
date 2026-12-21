#!/usr/bin/env bash
set -euo pipefail
algorithm_dir=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_OFFLINE=1
MODEL=${MODEL:-/models/qwen}
DATA=${DATA:-/data/smoke.jsonl}
OUT=${OUT:-${OUTPUT_DIR:-/output}}
LOG_DIR=${LOG_DIR:-$OUT}
MODE=${MODE:-dual}
mkdir -p "$OUT" "$LOG_DIR"
test -r "$MODEL/config.json" && test -r "$DATA" || { echo "检查挂载 $MODEL 和 $DATA"; exit 1; }
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 1' TERM INT
start_pool() {
  local bits=$1 port=$((8000+$1))
  local log_file="$LOG_DIR/kv$bits.log"
  local cache_args=(--kv-cache-dtype auto)
  if [[ "$bits" != 16 ]]; then
    local -x CUDA_VISIBLE_DEVICES="$2"
    cache_args=(--attention-backend TRITON_ATTN --kv-cache-dtype "int${bits}_per_token_head")
  fi
  vllm serve "$MODEL" --served-model-name qwen \
    --host 127.0.0.1 --port "$port" --dtype bfloat16 "${cache_args[@]}" --max-model-len 4096 \
    --max-num-seqs 4 --gpu-memory-utilization 0.80 --enforce-eager --no-enable-prefix-caching \
    >"$log_file" 2>&1 &
  local pid=$!
  pids+=("$pid")
  for ((i=0;i<900;i++)); do
    kill -0 "$pid" 2>/dev/null || break
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null; then return; fi
    sleep 1
  done
  tail -60 "$log_file"
  exit 1
}
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
case "$MODE" in
  baseline) start_pool 16;;
  dual)
    : "${devices[1]:?MODE=dual 需要两张可见 GPU}"
    start_pool 4 "${devices[0]}"
    start_pool 8 "${devices[1]}"
    ;;
  4|8) start_pool "$MODE" "${devices[0]}";;
  *) exit 2;;
esac
python3 "$algorithm_dir/evaluate.py" "$DATA" "$OUT" "$MODE"
