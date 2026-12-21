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
  local pid
  for pid in ${pids[@]+"${pids[@]}"}; do kill "$pid" 2>/dev/null || true; done
  for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" 2>/dev/null || true; done
  pids=()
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
  if [[ -n "${2:-}" ]]; then
    if [[ "$MIXKV_BACKEND" == ascend ]]; then
      local -x ASCEND_RT_VISIBLE_DEVICES="$2"
    else
      local -x CUDA_VISIBLE_DEVICES="$2"
    fi
  fi
  if [[ "$bits" != 16 ]]; then
    cache_args=(--kv-cache-dtype "int${bits}_per_token_head")
    if [[ "$MIXKV_BACKEND" != ascend ]]; then
      cache_args+=(--attention-backend TRITON_ATTN)
    fi
  fi
  printf '启动 KV%s，TP=%s，设备组=%s，日志=%s\n' "$bits" "$MIXKV_TP" "${2:-平台分配}" "$log_file"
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
  tail -60 "$log_file" || true
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  unset "pids[$((${#pids[@]} - 1))]"
  return 1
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
has_dual_devices() {
  [[ -n "$visible_devices" && ${#devices[@]} -ge $((2 * MIXKV_TP)) ]]
}

run_experiment() {
  local result_dir run_name
  result_dir=$(mktemp -d "$OUT/experiment.XXXXXX")
  run_name=${result_dir##*/}
  local LOG_DIR="$LOG_DIR/$run_name"
  mkdir -p "$LOG_DIR"
  export MIXKV_EXPERIMENT_LOG_DIR="$LOG_DIR"
  printf '实验结果目录 %s\n服务日志目录 %s\n' "$result_dir" "$LOG_DIR"

  # Stages update their entry even if a vLLM process or evaluation fails.
  local stage_status
  local baseline kv4 kv8 route=skipped_device_layout
  local first_group=
  if [[ -n "$visible_devices" && ${#devices[@]} -ge $MIXKV_TP ]]; then
    first_group=$(device_group 0)
  fi
  run_single_stage "$result_dir" baseline 16 "$first_group"
  baseline=$stage_status

  if has_dual_devices; then
    if start_pool 4 "$first_group"; then
      kv4=ready
    else
      kv4=startup_failed
    fi
    if start_pool 8 "$(device_group "$MIXKV_TP")"; then
      kv8=ready
    else
      kv8=startup_failed
    fi
    if [[ "$kv4" == ready ]]; then
      evaluate_stage "$result_dir" 4
      kv4=$stage_status
    fi
    if [[ "$kv8" == ready ]]; then
      evaluate_stage "$result_dir" 8
      kv8=$stage_status
    fi
    route=skipped_kv_probe
    if [[ "$kv4" == completed && "$kv8" == completed ]]; then
      evaluate_stage "$result_dir" route
      route=$stage_status
    fi
    cleanup
  else
    echo "当前设备列表无法划分两个 TP 组，按顺序探测 KV4 和 KV8。"
    run_single_stage "$result_dir" 4 4 "$first_group"
    kv4=$stage_status
    run_single_stage "$result_dir" 8 8 "$first_group"
    kv8=$stage_status
  fi

  python3 "$algorithm_dir/evaluate.py" "$DATA" "$result_dir" experiment \
    "baseline=$baseline" "4=$kv4" "8=$kv8" "route=$route"
}

evaluate_stage() {
  local result_dir=$1 stage=$2
  if mkdir -p "$result_dir/$stage" && \
      python3 "$algorithm_dir/evaluate.py" "$DATA" "$result_dir/$stage" "$stage"; then
    stage_status=completed
  else
    stage_status=evaluation_failed
  fi
  printf '阶段 %s %s\n' "$stage" "$stage_status"
}

run_single_stage() {
  local result_dir=$1 stage=$2 bits=$3 group=$4
  if start_pool "$bits" "$group"; then
    evaluate_stage "$result_dir" "$stage"
  else
    stage_status=startup_failed
    printf '阶段 %s %s\n' "$stage" "$stage_status"
  fi
  cleanup
}

case "$MODE" in
  experiment) run_experiment; exit $?;;
  baseline) start_pool 16;;
  dual)
    if ! has_dual_devices; then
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
