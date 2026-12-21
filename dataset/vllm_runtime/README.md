# 昇腾 vLLM 运行包

把与任务镜像配套的 Linux aarch64 vLLM wheel 和 vLLM-Ascend wheel 放到本目录的 `wheelhouse/`。每个包保留一个版本。使用 Python 3.12 时，需选择支持该 Python 与当前镜像 ABI、TorchNPU 和 CANN 的构建。已在同栈 Linux 容器离线安装好的完整 `site-packages/` 也可以放到本目录。

在仓库根目录运行 `python3 build.py --with-runtime`。生成的 `dataset-runtime.zip` 同时包含运行包和 48 条评测样本。将它上传到 WiseMLOps，算法入口使用 `bash start.sh`。在挂载目录与样例不同时，用 `runtime_dir` 指向解压后的运行包目录、包含运行包的评测目录或 ZIP 文件。

`start.sh` 在任务临时目录准备运行包，并核验两个 Python 包的实际来源。Torch、TorchNPU、CANN 和驱动由任务镜像提供。普通 `dataset.zip` 仅含评测数据与这份说明。
