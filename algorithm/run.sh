#!/usr/bin/env bash
# 启停 vLLM，按设备布局调度各阶段，并在作业退出时回收子进程。
set -euo pipefail
algorithm_dir=$(cd "$(dirname "$0")" && pwd)
if [[ $# == 0 ]]; then
  set -- vllm
fi
vllm_command=("$@")
worker_python=${MIXKV_PYTHON:-python3}
export HF_HUB_OFFLINE=1 VLLM_API_KEY=local
# 本地 vLLM 请求绕过平台 HTTP 代理。
export no_proxy="127.0.0.1,localhost,${no_proxy:-${NO_PROXY:-}}"
export NO_PROXY="$no_proxy"
MODEL=${MODEL:-/models/qwen}
DATA=${DATA:-/data/smoke.jsonl}
OUT=${OUT:-${OUTPUT_DIR:-/output}}
export LOG_DIR=${LOG_DIR:-$OUT}
MODE=${MODE:-dual}
MIXKV_BACKEND=${MIXKV_BACKEND:-cuda}
MIXKV_TP=${MIXKV_TP:-1}
MIXKV_MAX_LEN=${MIXKV_MAX_LEN:-4096}
MIXKV_MEMORY=${MIXKV_MEMORY:-0.85}
MIXKV_MODEL_DTYPE=${MIXKV_MODEL_DTYPE:-bfloat16}
MIXKV_STARTUP_TIMEOUT=${MIXKV_STARTUP_TIMEOUT:-900}
default_evaluator=direct
if [[ "$MODE" == experiment || "$MODE" == agent-baseline ]]; then default_evaluator=jiuwenswarm; fi
export MIXKV_EVALUATOR=${MIXKV_EVALUATOR:-$default_evaluator}
export MIXKV_BACKEND MIXKV_TP MIXKV_MAX_LEN MIXKV_MEMORY MIXKV_MODEL_DTYPE MODEL
mkdir -p "$OUT" "$LOG_DIR"
if [[ ! -r "$MODEL/config.json" || ! -r "$DATA" ]]; then
  echo "检查挂载 $MODEL 和 $DATA" >&2
  exit 1
fi

if [[ "$MIXKV_BACKEND" == ascend ]]; then
  device_var=ASCEND_RT_VISIBLE_DEVICES
  visible_devices=${ASCEND_RT_VISIBLE_DEVICES:-${MIXKV_LOGICAL_DEVICES:-}}
else
  device_var=CUDA_VISIBLE_DEVICES
  visible_devices=${CUDA_VISIBLE_DEVICES:-0,1}
fi
if [[ "$MODE" == agent-baseline && -n "${MIXKV_BASELINE_DEVICES:-}" ]]; then
  visible_devices=$MIXKV_BASELINE_DEVICES
fi
IFS=, read -ra devices <<< "$visible_devices"

pids=()
baseline_pids=()
stage_results=()
evaluate_pid=
setup_pid=
agent_dir=
serve_help=${MIXKV_BASELINE_SERVE_HELP:-}
# vLLM 和安装器各有进程组，清理时可以一并终止其工作进程。
new_session=("$worker_python" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])')

stop_group() {
  local pid=$1 i
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for ((i=0;i<20;i++)); do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

stop_pools() {
  local pid
  for pid in ${pids[@]+"${pids[@]}"}; do stop_group "$pid"; done
  pids=()
  unset MIXKV_API_BASE_4 MIXKV_MODEL_4 MIXKV_API_BASE_8 MIXKV_MODEL_8 MIXKV_API_BASE_16 MIXKV_MODEL_16
}

cleanup() {
  local pid
  for pid in ${baseline_pids[@]+"${baseline_pids[@]}"}; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in ${baseline_pids[@]+"${baseline_pids[@]}"}; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "$setup_pid" ]]; then stop_group "$setup_pid"; fi
  if [[ -n "$evaluate_pid" ]]; then
    kill -TERM "$evaluate_pid" 2>/dev/null || true
    wait "$evaluate_pid" 2>/dev/null || true
  fi
  stop_pools
  if [[ -n "$agent_dir" ]]; then rm -rf -- "$agent_dir"; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

prepare_agent() {
  [[ "$MIXKV_EVALUATOR" == jiuwenswarm ]] || return 0
  local init_log="$LOG_DIR/jiuwenswarm-init.log" status=0
  unset MIXKV_AGENT_CLI
  agent_dir=$(mktemp -d) || return 1
  MIXKV_AGENT_DIR=$(cd "$agent_dir" && pwd -P) || return 1
  export MIXKV_AGENT_DIR
  export JIUWENSWARM_HOME="$MIXKV_AGENT_DIR" JIUWENSWARM_DATA_DIR="$MIXKV_AGENT_DIR/.jiuwenswarm"
  export JIUWENSWARM_CONFIG_DIR="$JIUWENSWARM_DATA_DIR/config"
  "${new_session[@]}" "$worker_python" "$algorithm_dir/agent.py" "$MIXKV_AGENT_DIR" \
    "${MIXKV_AGENT_BIN_DIR:-}" "${MIXKV_AGENT_WHEELHOUSE:-}" \
    >"$agent_dir/cli" 2>"$init_log" &
  setup_pid=$!
  wait "$setup_pid" || status=$?
  setup_pid=
  if [[ "$status" == 0 ]] && IFS= read -r MIXKV_AGENT_CLI <"$agent_dir/cli"; then
    export MIXKV_AGENT_CLI
    return 0
  fi
  tail -40 "$init_log" >&2
  printf 'JiuwenSwarm 初始化失败，保留 vLLM 探测结果。日志 %s\n' "$init_log" >&2
  return 1
}

serve_supports() {
  [[ "${MIXKV_PROFILE:-}" == modelarts ]] || return 0
  grep -Eq -- "(^|[^[:alnum:]_-])$1([^[:alnum:]_-]|$)" "$serve_help"
}

read_serve_help() {
  [[ "${MIXKV_PROFILE:-}" == modelarts && -z "$serve_help" ]] || return 0
  serve_help="$LOG_DIR/vllm-serve-help.log"
  if ! "$worker_python" -c '
import subprocess
import sys

for flag in ("--help=all", "--help"):
    try:
        result = subprocess.run([*sys.argv[1:], "serve", flag], timeout=90,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        print(error, flush=True)
        continue
    sys.stdout.buffer.write(result.stdout)
    if result.returncode == 0:
        break
else:
    raise SystemExit(1)
' "${vllm_command[@]}" >"$serve_help" 2>&1; then
    printf '无法探测 vLLM 可选启动参数，查看 %s\n' "$serve_help" >&2
  fi
}

start_pool() {
  local bits=$1 group=${2:-} port model
  read_serve_help
  port=$("$worker_python" -c 'import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])') || return 1
  local api_base="http://127.0.0.1:$port/v1"
  local log_file="$LOG_DIR/kv$bits.log"
  local cache_dtype
  case "$bits" in
    16) cache_dtype=auto;;
    4|8) cache_dtype="int${bits}_per_token_head";;
    fp8|fp8_*) cache_dtype="$bits";;
  esac
  local serve_args=(--kv-cache-dtype "$cache_dtype")
  if [[ -n "${MIXKV_QUANTIZATION:-}" ]]; then
    serve_args+=(--quantization "$MIXKV_QUANTIZATION")
  fi
  if [[ ( "$bits" == 4 || "$bits" == 8 || "$bits" == fp8_per_token_head ) && "$MIXKV_BACKEND" != ascend ]]; then
    serve_args+=(--attention-backend TRITON_ATTN)
  fi
  if [[ "${MIXKV_DISABLE_THINKING:-0}" == 1 ]]; then
    if serve_supports --language-model-only; then
      serve_args+=(--language-model-only)
    else
      echo '当前 vLLM CLI 未列出 --language-model-only，本次按模型默认配置启动。' >&2
    fi
  fi
  if [[ "$MIXKV_EVALUATOR" == jiuwenswarm && -n "${MIXKV_TOOL_CALL_PARSER:-}" ]]; then
    if serve_supports --enable-auto-tool-choice && serve_supports --tool-call-parser; then
      serve_args+=(--enable-auto-tool-choice --tool-call-parser "$MIXKV_TOOL_CALL_PARSER")
    else
      echo '当前 vLLM CLI 未列出自动工具调用参数，工具题结果可能无法通过。' >&2
    fi
    if [[ "${MIXKV_DISABLE_THINKING:-0}" == 1 ]] && serve_supports --reasoning-parser; then
      serve_args+=(--reasoning-parser qwen3)
    fi
  fi
  if [[ -n "$group" ]]; then local -x "$device_var=$group"; fi

  printf '启动 KV%s，TP=%s，设备组=%s，API=%s，日志=%s\n' \
    "$bits" "$MIXKV_TP" "${group:-平台分配}" "$api_base" "$log_file"
  "${new_session[@]}" "${vllm_command[@]}" serve "$MODEL" --served-model-name qwen \
    --host 127.0.0.1 --port "$port" --dtype "$MIXKV_MODEL_DTYPE" "${serve_args[@]}" \
    --tensor-parallel-size "$MIXKV_TP" --max-model-len "$MIXKV_MAX_LEN" \
    --max-num-seqs 4 --gpu-memory-utilization "$MIXKV_MEMORY" --enforce-eager --no-enable-prefix-caching \
    >"$log_file" 2>&1 &
  local pid=$!
  pids+=("$pid")
  local deadline=$((SECONDS + MIXKV_STARTUP_TIMEOUT))
  while ((SECONDS < deadline)); do
    kill -0 "$pid" 2>/dev/null || break
    if model=$("$worker_python" "$algorithm_dir/evaluate.py" --discover-model "$api_base" 2>/dev/null) && \
        kill -0 "$pid" 2>/dev/null; then
      export "MIXKV_API_BASE_$bits=$api_base" "MIXKV_MODEL_$bits=$model"
      printf 'KV%s 已就绪，模型=%s，API=%s\n' "$bits" "$model" "$api_base"
      return 0
    fi
    sleep 1
  done
  printf 'KV%s 未在 %s 返回可用模型，查看 %s\n' "$bits" "$api_base/models" "$log_file" >&2
  tail -60 "$log_file" || true
  stop_group "$pid"
  unset "pids[$((${#pids[@]} - 1))]"
  return 1
}

device_group() {
  local IFS=,
  echo "${devices[*]:$1:MIXKV_TP}"
}

has_dual_devices() {
  [[ -n "$visible_devices" && ${#devices[@]} -ge $((2 * MIXKV_TP)) ]]
}

record_stage() {
  stage_results+=("$1=$2")
  printf '阶段 %s %s\n' "$1" "$2"
}

evaluate_stage() {
  local result_dir=$1 stage=$2 status=1
  if mkdir -p "$result_dir/$stage"; then
    status=0
    run_evaluation "$result_dir/$stage" "$stage" || status=$?
  fi
  case "$status" in
    0) record_stage "$stage" completed;;
    3) record_stage "$stage" probe_failed;;
    *) record_stage "$stage" evaluation_failed;;
  esac
  return "$status"
}

run_worker() {
  local status=0
  local script=$1
  shift
  "$worker_python" "$algorithm_dir/$script" "$DATA" "$@" &
  evaluate_pid=$!
  wait "$evaluate_pid" || status=$?
  evaluate_pid=
  return "$status"
}

run_evaluation() {
  run_worker evaluate.py "$@"
}

run_single_stage() {
  local result_dir=$1 stage=$2 bits=$3 group=$4
  if start_pool "$bits" "$group"; then
    evaluate_stage "$result_dir" "$stage" || true
  else
    record_stage "$stage" startup_failed
  fi
  stop_pools
}

run_dual_stages() {
  local result_dir=$1 bits route_ready=1
  local -a startup_failed=()
  start_pool 4 "$(device_group 0)" || startup_failed[4]=1
  start_pool 8 "$(device_group "$MIXKV_TP")" || startup_failed[8]=1

  # 两档分别记录启动与解码结果，路由评测复用两个已通过的实例。
  for bits in 4 8; do
    if [[ "${startup_failed[$bits]:-0}" == 1 ]]; then
      record_stage "$bits" startup_failed
      route_ready=0
      continue
    fi
    evaluate_stage "$result_dir" "$bits" || route_ready=0
  done
  if [[ "$route_ready" == 1 ]]; then
    evaluate_stage "$result_dir" route || true
  else
    record_stage route skipped_kv_probe
  fi
  stop_pools
}

run_experiment() {
  local result_dir first_group=
  result_dir=$(mktemp -d "$OUT/experiment.XXXXXX")
  LOG_DIR="$LOG_DIR/${result_dir##*/}"
  mkdir -p "$LOG_DIR"
  export MIXKV_EXPERIMENT_LOG_DIR="$LOG_DIR"
  printf '实验结果目录 %s\n服务日志目录 %s\n' "$result_dir" "$LOG_DIR"
  prepare_agent || true

  if [[ -n "$visible_devices" && ${#devices[@]} -ge $MIXKV_TP ]]; then
    first_group=$(device_group 0)
  fi
  run_single_stage "$result_dir" baseline 16 "$first_group"

  if has_dual_devices; then
    run_dual_stages "$result_dir"
  else
    echo "当前设备列表无法划分两个 TP 组，按顺序探测 KV4 和 KV8。"
    run_single_stage "$result_dir" 4 4 "$first_group"
    run_single_stage "$result_dir" 8 8 "$first_group"
    record_stage route skipped_device_layout
  fi
  run_evaluation "$result_dir" experiment "${stage_results[@]}"
}

run_baseline_stage() {
  local result_dir=$1 precision=$2 group=$3 bits
  case "$precision" in
    bf16|fp16) bits=16;;
    int8) bits=8;;
    int4) bits=4;;
    fp8|fp8_e4m3|fp8_e5m2|fp8_per_token_head) bits="$precision";;
    *) echo "未知基线精度 $precision" >&2; return 2;;
  esac
  if ! start_pool "$bits" "$group"; then
    return 5
  fi
  mkdir -p "$result_dir/$precision"
  export MIXKV_STAGE_DEVICE_GROUP="$group"
  run_worker agent_baseline.py "$result_dir/$precision" "$precision"
}

run_agent_baseline() {
  local result_dir precision group status first slot
  local parallelism=${MIXKV_BASELINE_PARALLELISM:-1}
  local -a precisions
  read -ra precisions <<< "${MIXKV_BASELINE_PRECISIONS:-bf16 int8}"
  result_dir=$(mktemp -d "$OUT/agent-baseline.XXXXXX")
  LOG_DIR="$LOG_DIR/${result_dir##*/}"
  mkdir -p "$LOG_DIR"
  printf 'Agent 基线结果目录 %s\n服务日志目录 %s\n' "$result_dir" "$LOG_DIR"
  prepare_agent || true
  read_serve_help

  for ((first=0; first<${#precisions[@]}; first+=parallelism)); do
    for ((slot=0; slot<parallelism && first+slot<${#precisions[@]}; slot++)); do
      precision=${precisions[first+slot]}
      group=
      if [[ -n "${MIXKV_BASELINE_DEVICES:-}" ]]; then group=$(device_group "$((slot * MIXKV_TP))"); fi
      # A separate runner owns each engine process group and its cleanup trap.
      MIXKV_BASELINE_STAGE="$precision" MIXKV_STAGE_DEVICE_GROUP="$group" \
        MIXKV_BASELINE_SERVE_HELP="$serve_help" OUT="$result_dir" \
        /bin/bash "$algorithm_dir/run.sh" "${vllm_command[@]}" &
      baseline_pids[slot]=$!
    done
    for slot in "${!baseline_pids[@]}"; do
      precision=${precisions[first+slot]}
      status=0
      wait "${baseline_pids[slot]}" || status=$?
      unset 'baseline_pids[slot]'
      case "$status" in
        0) record_stage "$precision" completed;;
        3) record_stage "$precision" probe_failed;;
        4) record_stage "$precision" completed_with_errors;;
        5) record_stage "$precision" startup_failed;;
        *) record_stage "$precision" evaluation_failed;;
      esac
    done
  done
  run_worker agent_baseline.py "$result_dir" summary "${stage_results[@]}"
}

main() {
  if [[ "$MODE" == experiment ]]; then
    run_experiment
    return
  fi
  if [[ "$MODE" == agent-baseline ]]; then
    if [[ -n "${MIXKV_BASELINE_STAGE:-}" ]]; then
      run_baseline_stage "$OUT" "$MIXKV_BASELINE_STAGE" "${MIXKV_STAGE_DEVICE_GROUP:-}"
    else
      run_agent_baseline
    fi
    return
  fi

  prepare_agent || true
  local group=
  case "$MODE" in
    baseline) start_pool 16;;
    dual)
      if ! has_dual_devices; then
        echo "MODE=dual 需要 $((2 * MIXKV_TP)) 个设备，昇腾需提供 ASCEND_RT_VISIBLE_DEVICES 列表"
        return 2
      fi
      start_pool 4 "$(device_group 0)"
      start_pool 8 "$(device_group "$MIXKV_TP")"
      ;;
    4|8)
      if [[ "$MIXKV_BACKEND" != ascend ]]; then
        if [[ ${#devices[@]} -lt $MIXKV_TP ]]; then
          echo "MODE=$MODE 需要 $MIXKV_TP 个设备"
          return 2
        fi
        group=$(device_group 0)
      fi
      start_pool "$MODE" "$group"
      ;;
    *) return 2;;
  esac
  run_evaluation "$OUT" "$MODE"
}

main
