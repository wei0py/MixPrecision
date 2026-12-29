#!/usr/bin/env bash
# Run from the local 910B container using the existing CANN and conda runtimes.
set -euo pipefail
algorithm_dir=$(cd "$(dirname "$0")" && pwd)
conda_envs=${MIXKV_DEV_CONDA_ENVS:-}

python=${MIXKV_DEV_PYTHON:-}
if [[ -z "$python" ]]; then
  active_conda=${CONDA_PREFIX:-}
  case "${active_conda##*/}" in
    verl910|verl-cann91-py312) python="$active_conda/bin/python";;
    *)
      if [[ -z "$conda_envs" ]]; then
        echo '请设置 MIXKV_DEV_PYTHON 或 MIXKV_DEV_CONDA_ENVS。' >&2
        exit 2
      fi
      python="$conda_envs/verl910/bin/python"
      ;;
  esac
  if [[ ! -x "$python" && -n "$conda_envs" ]]; then
    python="$conda_envs/verl-cann91-py312/bin/python"
  fi
fi
if ! "$python" -E -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
  echo '需要 verl910 / verl-cann91-py312 的 Python 3.12，可用 MIXKV_DEV_PYTHON 指定。' >&2
  exit 2
fi

cann_env=${MIXKV_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}
if [[ -r "$cann_env" ]]; then
  set +u
  source "$cann_env"
  set -u
elif [[ -n "${MIXKV_CANN_ENV:-}" ]]; then
  printf '无法读取 CANN 环境脚本 %s\n' "$cann_env" >&2
  exit 2
fi

exec "$python" -E "$algorithm_dir/main.py" --profile dev "$@"
