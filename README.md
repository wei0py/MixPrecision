# 方案一平台联调
按 Linux amd64、两张 NVIDIA GPU、单容器批任务设计。建议每张 24 GB，支持 BF16，宿主驱动兼容 CUDA 13.2。建议共享内存 8 GB。镜像和权重需在联网机单独准备。

```bash
docker pull --platform linux/amd64 vllm/vllm-openai:v0.35.0
docker save -o vllm-0.35.0.tar vllm/vllm-openai:v0.35.0
# 联网机先安装 huggingface_hub，使用其 hf 命令
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir qwen
tar -czf qwen.tar.gz qwen
```

平台导入镜像 tar，解压权重、数据和算法包。将 qwen 目录挂到 /models/qwen，确保 config.json 在该目录第一层。数据文件挂到 /data/smoke.jsonl，算法目录挂到 /algo，可写结果目录挂到 /output。覆盖镜像 ENTRYPOINT 为 /bin/bash，参数 /algo/run.sh。无需外网和对外端口。若平台只能构建镜像，在解压后的算法目录运行 docker build -t mixkv:0.1 . 后导出该镜像，算法已内置。

普通 Docker 服务器在导入镜像并解压各包后，可按以下目录运行。

```bash
mkdir -p output
docker run --rm --gpus all --shm-size=8g --entrypoint /bin/bash \
  -v "$PWD/qwen:/models/qwen:ro" -v "$PWD/dataset:/data:ro" \
  -v "$PWD/algorithm:/algo:ro" -v "$PWD/output:/output" \
  vllm/vllm-openai:v0.35.0 /algo/run.sh
```

默认 MODE=dual。两个本地服务分别监听 8004 和 8008，依次启动，就绪后同时驻留。脚本顺序跑全 KV4、全 KV8、规则路由，分别输出 4.jsonl、8.jsonl、route.jsonl 和两份服务日志，跑完退出。检查路由结果中 bits 各 6 条，核对日志中的后端与 KV 类型。单卡在 docker run 镜像名前分别添加 -e MODE=4 和 -e MODE=8 跑两次，只验证固定精度。重复运行会覆盖同名文件。

样本为合成中文运维分类和工单检索，risk 和 task 由调用者提供。正确性采用去除首尾空白后完全匹配，耗时为客户端请求时间，含冷启动后的首次推理开销。仅用于联调，不能据此判断性能或精度收益。
