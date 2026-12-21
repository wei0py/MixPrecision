#!/usr/bin/env bash
set -euo pipefail
algorithm_dir=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_OFFLINE=1
MODEL=${MODEL:-/models/qwen}
DATA=${DATA:-/data/smoke.jsonl}
OUT=${OUT:-${OUTPUT_DIR:-/output}}
LOG_DIR=${LOG_DIR:-$OUT}
MODE=${MODE:-dual}
MIXKV_BACKEND=${MIXKV_BACKEND:-cuda}
MIXKV_TP=${MIXKV_TP:-1}
MIXKV_MAX_LEN=${MIXKV_MAX_LEN:-4096}
MIXKV_MEMORY=${MIXKV_MEMORY:-0.85}
export MIXKV_BACKEND MIXKV_TP MIXKV_MAX_LEN MIXKV_MEMORY MODEL
mkdir -p "$OUT" "$LOG_DIR"
test -r "$MODEL/config.json" && test -r "$DATA" || { echo "检查挂载 $MODEL 和 $DATA"; exit 1; }
pids=()
cleanup() {
  for pid in ${pids[@]+"${pids[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 1' TERM INT
start_pool() {
  local bits=$1 port=$((8000+$1))
  local log_file="$LOG_DIR/kv$bits.log"
  local cache_args=(--kv-cache-dtype auto)
  local serve_args=(--tensor-parallel-size "$MIXKV_TP" --max-model-len "$MIXKV_MAX_LEN")
  if [[ "${MIXKV_DISABLE_THINKING:-0}" == 1 ]]; then
    serve_args+=(--language-model-only)
  fi
  if [[ "$bits" != 16 ]]; then
    cache_args=(--kv-cache-dtype "int${bits}_per_token_head")
    if [[ "$MIXKV_BACKEND" == ascend ]]; then
      if [[ $# == 2 ]]; then local -x ASCEND_RT_VISIBLE_DEVICES="$2"; fi
    else
      local -x CUDA_VISIBLE_DEVICES="$2"
      cache_args+=(--attention-backend TRITON_ATTN)
    fi
  fi
  vllm serve "$MODEL" --served-model-name qwen \
    --host 127.0.0.1 --port "$port" --dtype bfloat16 "${cache_args[@]}" \
    "${serve_args[@]}" \
    --max-num-seqs 4 --gpu-memory-utilization "$MIXKV_MEMORY" --enforce-eager --no-enable-prefix-caching \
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
if [[ "$MIXKV_BACKEND" == ascend ]]; then
  visible_devices=${ASCEND_RT_VISIBLE_DEVICES:-}
else
  visible_devices=${CUDA_VISIBLE_DEVICES:-0,1}
fi
IFS=, read -ra devices <<< "$visible_devices"
device_group() {
  local IFS=,
  echo "${devices[*]:$1:MIXKV_TP}"
}
case "$MODE" in
  baseline) start_pool 16;;
  dual)
    if [[ -z "$visible_devices" || ${#devices[@]} -lt $((2 * MIXKV_TP)) ]]; then
      echo "MODE=dual 需要 $((2 * MIXKV_TP)) 个设备；昇腾需提供平台分配的 ASCEND_RT_VISIBLE_DEVICES 列表"
      exit 2
    fi
    start_pool 4 "$(device_group 0)"
    start_pool 8 "$(device_group "$MIXKV_TP")"
    ;;
  4|8)
    if [[ "$MIXKV_BACKEND" == ascend ]]; then
      start_pool "$MODE"
    else
      if [[ ${#devices[@]} -lt $MIXKV_TP ]]; then
        echo "MODE=$MODE 需要 $MIXKV_TP 个设备"
        exit 2
      fi
      start_pool "$MODE" "$(device_group 0)"
    fi
    ;;
  *) exit 2;;
esac
python3 "$algorithm_dir/evaluate.py" "$DATA" "$OUT" "$MODE"
