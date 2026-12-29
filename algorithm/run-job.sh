#!/bin/bash
set -eo pipefail
algorithm_dir=$(cd "$(dirname "$0")" && pwd)
conda_envs=${MIXKV_DEV_CONDA_ENVS:-}
python=${MIXKV_JOB_PYTHON:-${MIXKV_DEV_PYTHON:-}}
if [[ -z "$python" ]]; then
  if [[ -z "$conda_envs" ]]; then
    echo '请设置 MIXKV_JOB_PYTHON、MIXKV_DEV_PYTHON 或 MIXKV_DEV_CONDA_ENVS。' >&2
    exit 2
  fi
  python="$conda_envs/verl910/bin/python"
fi
cann_env=${MIXKV_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}
atb_env=${MIXKV_ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}
atb_lib=${MIXKV_ATB_LIB:-/usr/local/Ascend/nnal/atb/9.1.0/atb/cxx_abi_1/lib}
if [[ ! -x "$python" ]]; then
  printf '无法执行作业 Python %s\n' "$python" >&2
  exit 2
fi
set +u
if [[ -r "$cann_env" ]]; then
  source "$cann_env"
  export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-$(dirname "$cann_env")}
elif [[ -n "${MIXKV_CANN_ENV:-}" ]]; then
  printf '无法读取 CANN 环境脚本 %s\n' "$cann_env" >&2
  exit 2
fi
if [[ -r "$atb_env" ]]; then
  source "$atb_env"
fi
set -u
if [[ -d "$atb_lib" ]]; then
  export LD_LIBRARY_PATH="$atb_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
exec "$python" -u "$algorithm_dir/main.py" --output-to-logs "$@"
