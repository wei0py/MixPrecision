#!/bin/bash
set +u
source /usr/local/Ascend/cann-9.1.0/set_env.sh
set -u
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec /home/ma-user/anaconda3/envs/verl910/bin/python -u main.py "$@"
