#!/usr/bin/env bash
set -euo pipefail

algorithm_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_work=$(mktemp -d "${TMPDIR:-/tmp}/mixkv-runtime.XXXXXX")
task_pid=

cleanup() {
    rm -rf -- "$runtime_work"
}

forward_signal() {
    local status=$1 signal=$2
    if [[ -n "$task_pid" ]]; then
        kill -s "$signal" "$task_pid" 2>/dev/null || true
        wait "$task_pid" || true
    fi
    exit "$status"
}

trap cleanup EXIT
trap 'forward_signal 143 TERM' TERM
trap 'forward_signal 130 TERM' INT
export MIXKV_RUNTIME_WORK_DIR="$runtime_work"
python3 -u "$algorithm_dir/main.py" "$@" &
task_pid=$!
wait "$task_pid"
