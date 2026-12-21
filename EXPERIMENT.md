# WiseMLOps 八卡联调

原检查记录仅确认 aarch64 镜像可见两个 Ascend910_9382，vLLM 为 0.28.0+empty，vLLM-Ascend 为 0.19.1rc2.dev2002+ge5118d151。尚无当前八卡任务的实测数据。Qwen3.5-35B-A3B 的 BF16 权重粗估为 70 GB，理想四等分约 17.5 GB/设备。激活参数约 3B 不能用来估算常驻权重。另需考虑复制参数、激活、工作区、缓存、通信及可用显存。

## 使用数据资产里的运行包

按 [运行包说明](dataset/vllm_runtime/README.md) 准备配套 wheel 并构建 `dataset-runtime.zip`。在 WiseMLOps 选择该数据资产及 `omni_rl_data_zck`，算法入口设为 `start.sh`。后文的 Argument 可直接沿用。入口会核验实际包来源，报告会记录 `runtime_overlay`。对照镜像自带的运行环境时，使用 `main.py`。

## 比较镜像

用同一模型资产和 `mode=check backend=ascend runtime_source=image image_label=a3_test_1` 比较镜像。轻量检查申请一张 NPU，核对 vLLM CLI、实际后端、BF16 设备加法和目标模型的架构检查。重点比较 `env-check.json` 里的 `status`、`packages`、`ascend`、`active_runtime` 和 `checks.model_config`。通过后可以提交 `mode=check backend=ascend runtime_source=image check_inference=true tensor_parallel_size=4`，用四张可见 NPU 尝试 BF16 权重加载和一条真实生成。实验用的 48 条数据与 KV4／KV8 核验在后续 `experiment` 任务运行。

## 首次探测

在同一个容器申请 8 个可见设备，使用原昇腾镜像，注册 algorithm.zip，入口 main.py，选择模型资产 omni_rl_data_zck。平台需要注入资产路径、OUTPUT_DIR 和可选的 LOG_DIR。也可显式传入 --model-dir、--output-dir 和 --log-dir。模型应直接包含 config.json。算法包已含 48 条题，无需另挂数据。若平台设置了 DATA，它会覆盖内置题，请核对日志中的数据路径和数量。

```text
mode=experiment backend=ascend tensor_parallel_size=4 max_model_len=4096 probe_only=true
```

如果 WiseMLOps 的 Argument 界面按键值逐项配置，使用 mode、backend、tensor_parallel_size、max_model_len 和 probe_only 作为参数名。平台注入模型资产和输出目录时沿用原值。终端也支持原有的双横线参数。

ASCEND_RT_VISIBLE_DEVICES 需为平台分配的逗号分隔数字列表。请保留平台原值。先用前四卡跑 BF16，再释放进程组。随后用前四卡启动 KV4，后四卡启动 KV8，评测两池和混合路由。若平台只暴露一组，或未提供列表，experiment 改为串行，跳过混合。显式空列表、无效编号、重复、少于 TP 均失败。dual 必须能分两组。多节点合计 8 卡不能替代单容器 8 卡。

每个服务健康检查限时约 900 秒，单次推理超时 120 秒。停止时向独立进程组发 TERM，25 秒后升级 KILL，再等 5 秒。清理失败会中止后续加载。仍需平台确认没有脱离进程组的 worker 以及 NPU 内存已回收。

## 读报告

查看 OUTPUT_DIR/experiment.*/report.json 和 report.md。逐条输出位于阶段子目录。日志位于 LOG_DIR 对应子目录的 kv16.log、kv4.log、kv8.log。无 LOG_DIR 时与结果同目录。

- vLLM 启动失败时，任务日志和 report.json 的 startup_diagnostics 会保留退出码及服务日志末尾。若三档都启动失败，先看 BF16 的 kv16.log，定位第一条运行时错误。
- vLLM 子进程默认启用 Python 崩溃堆栈。若 BF16 在模型架构检查阶段出现原生崩溃，实验会跳过同模型的量化阶段。此时先用可验证的 Ascend 镜像跑 BF16 基线，再恢复双池实验。
- stages 表示执行情况。accepted 才表示全流程严格验收。probe_only 允许证据不足或设备分组跳过，退出 0 也保持 accepted=false。
- 量化回退、启动失败、请求异常、任意空答、finish_reason 非 stop、混合组仅覆盖一个池都会返回非零，保留已有数据。默认不设置正确率门槛，可用 --min-exact-match 0.8 等按业务要求设置每阶段下限。
- verification 记录日志文件、证据行号、目标类型、实际类型及后端。只有日志显式出现 actual / active / effective KV cache dtype 和明确 Attention 后端时才判 verified。示例为 effective_kv_cache_dtype=int4_per_token_head 与 Using ASCEND attention backend。示例来自测试替身。仅有参数回显、帮助列表、端口号或普通配置字段均不足。检测到回退或类型冲突会判 mismatch。BF16 请求是 auto，也要求实际 bfloat16 或 bf16。
- 解析规则保守，当前镜像可能完全不打印这些信息。遇到 unverified 请对照日志与对应版本后端实现，必要时在实际缓存分配处补充诊断日志并调整解析器。日志检查无法单独证明每一层或每张卡使用的物理存储格式。
- 48 条默认题每阶段各跑一遍，另有预热。混合组应为 18/30。检查 policies 下的 prompt_tokens_by_bits、exact_match_by_task、length_stops 和 empty_answers。短答与串行请求仅用于联调。

## 严格验收

```text
mode=experiment backend=ascend tensor_parallel_size=4 max_model_len=4096 strict=true
```

严格是默认行为。两档未核实会跳过混合。四阶段完成且基线及两池均验证后才成功。单独执行 baseline、4、8、dual 时只验收所选阶段。若资源不足可换 TP，双池总设备需求为 2 × TP。

## 测试和打包

在仓库根目录执行 python3 build.py，再执行 python3 -m unittest discover -s tests -v。测试模拟设备、vLLM 和 HTTP，不访问真实模型。任务来源见 dataset/SOURCES.md。选择 --dataset 可传 JSONL、含一个 smoke.jsonl 的 ZIP 或目录。离线任务无需联网。

需要官方 GSM8K 题时，在可联网环境运行 python3 import_gsm8k.py --count 32，或用 --file 指向官方 test.jsonl。生成的 extended.jsonl 包含 48 条默认题和官方测试集前 32 题，并附来源与序号，输出源文件 SHA256。显式用 --dataset 挂载该文件。此模式改用短答提示和精确匹配，不能与官方评分直接比较。
