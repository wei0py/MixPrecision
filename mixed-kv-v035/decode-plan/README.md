# 融合读取的 CPU 计划构造优化

[增量补丁](vllm-ascend-decode-plan.patch) · [CPU 对照脚本](verify.py) · [优化计划第九节](../../docs/资料/2026-12-29_next-plan-after-round3.md#九第六轮后的开发顺序)

适用于 [vLLM-Ascend `624d2b7`](https://github.com/wei0py/vllm-ascend/commit/624d2b755bcf52bc270dc440a314c7728f6081db) 和 [`37717aa`](https://github.com/wei0py/vllm-ascend/commit/37717aaa403cd76e79ffd29e0cb71a84ea3d6cec)。沿用 [#34](https://github.com/wei0py/MixPrecision/pull/34) 的 `fuse_decode_kv` 入口。此补丁独立应用，未改 vLLM 或 vLLM-Ascend 远端分支。

## 改动范围

`_make_fused_decode_plan` 原来为每个 tile 生成一个 Python 六元组，再由 PyTorch 逐项构造 CPU tensor。长上下文时，改为每请求记录一次行号、长度、输出偏移和精度编号。NumPy 批量计算每块所属请求、行内位置、有效长度、写回位置和当前 token，直接填充连续 int32 数组。用 `torch.from_numpy` 共享这份 CPU 数据，沿用原有设备传输。总 token 数小于 `128 × tile_size` 时仍走原循环。这是减少短输入开销的候选阈值，尚未在 910B 主机调优。

保留原有格式分组、页布局、尾块、写入与校验逻辑。计划在同一步的 attention 层间共享，节省的时间只计一次。该补丁不减少设备端 gather 的历史读取量，不影响普通纯 BF16 路径。

## CPU 结果

本地 macOS arm64，PyTorch 2.16.0，NumPy 2.3.5，torch 单线程。两版均已验证正向应用与反向撤销。每个版本各 468 组计划逐字段一致，格式转换均返回原有回退值。覆盖 block 128 / 640、tile 16 / 32 / 64、短尾与整块、阈值两侧、混排、写入和校验开关。输入和页表为合成数据，脚本只替代 arena 的格式顺序依赖。

下表是纯 INT8、block 128、tile 32、write-on、关闭校验的 CPU 计划构造时间。交替顺序计时 10 轮，取每轮单次均值的中位数。单位为 µs，左右为原实现和补丁版。

| 并发 / 上下文 | `624d2b7` | `37717aa` |
| --- | ---: | ---: |
| 1 / 512 | 6.1 → 6.2 | 6.2 → 6.3 |
| 16 / 300 | 42.6 → 14.9 | 42.9 → 15.0 |
| 16 / 2048 | 251.0 → 19.7 | 252.6 → 19.4 |
| 16 / 4096 | 494.2 → 24.4 | 503.3 → 25.1 |
| 16 / 16384 | 2024.2 → 58.5 | 2036.4 → 59.4 |

短输入未见收益。表中不含设备传输、算子或模型执行。910B 的整步复测见下节。

## 910B 复测

[#35 第六轮](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587) 在 vLLM `08bdd90` 上比较 `624d2b7` 与 [`e25aae6`](https://github.com/wei0py/vllm-ascend/commit/e25aae6d7fa645c6614ed11112d71ee1089bf20a)。两版 smoke 通过且输出 token 一致。短请求满批 step 260.18→260.05 ms，c16 长混批满批 step 2091.04→2033.88 ms，整轮 94.702→93.255 s。仅同卡顺序计时，长请求各两轮，无法确认差异由补丁带来。保留可选补丁，后续随新代码交叉计时，不重跑旧矩阵。

## 应用、验证与回退

在独立的 vLLM-Ascend 工作树中选定上述任一提交，`MIXPRECISION` 指向含此目录的 MixPrecision 检出。CPU 脚本只依赖 Python 3.10+、NumPy 和 PyTorch，从两份可信源码导入计划函数。

```sh
set -eu
candidate="$MIXPRECISION/mixed-kv-v035/decode-plan"
src=vllm_ascend/attention/mixed_kv.py
before=$(mktemp -d)
git apply --check "$candidate/vllm-ascend-decode-plan.patch"
cp "$src" "$before/original.py"
git apply "$candidate/vllm-ascend-decode-plan.patch"
python3 "$candidate/verify.py" "$before/original.py" "$src"
```

回退时在同一工作树执行 `git apply -R "$candidate/vllm-ascend-decode-plan.patch"`。对接 910B 时只切换该补丁，保持 #34 的版本、KV 格式、写入开关和请求流一致。先比较描述符、页字节与生成结果，再关闭 trace 计时。用短请求检查回归，用长上下文核对主机耗时、TPOT 和端到端变化。不要把其他候选的收益叠加到本补丁。
