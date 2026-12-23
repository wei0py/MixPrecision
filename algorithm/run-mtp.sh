#!/bin/bash
set +u
source /usr/local/Ascend/cann-9.1.0/set_env.sh
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
ATB_LIB=/usr/local/Ascend/nnal/atb/9.1.0/atb/cxx_abi_1/lib
export LD_LIBRARY_PATH="$ATB_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >&2
ldd /home/ma-user/anaconda3/envs/feilian910/lib/python3.12/site-packages/torch_npu/lib/libop_plugin_atb.so | grep atb >&2
set -u
exec /home/ma-user/anaconda3/envs/verl910/bin/python -u main.py --output-to-logs "$@"
