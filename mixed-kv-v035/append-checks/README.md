# MixKV append 校验修复

针对 [vLLM-Ascend `69206c1`](https://github.com/wei0py/vllm-ascend/commit/69206c185a8b2ab6014afe36cc81bdaaf89f8474) 的 [#35 第六轮失败](https://github.com/wei0py/MixPrecision/pull/35#issuecomment-8182544587)。本目录提供[增量补丁](append-checks.patch)与[CPU 校验脚本](verify.py)。只修改探针与错误诊断，写入算法、0.1% 比例门槛和默认关闭的 `fuse_decode_kv_write` 均保持原样。

## 为什么改

1. INT8/INT4 的码值和 FP32 scale 放在 BF16 行里。相同位模式按浮点比较时可能遇到 NaN，符号不同的零也可能被视为相等。恢复当前槽位后，改为对两个缓存的 int16 视图逐位比较。当前量化槽仍走已有的码值和 scale 校验。
2. 原 `max_tie_distance` 覆盖全部元素，无法确定出错的元素是否在舍入中点。新字段 `max_mismatch_distance_to_half` 只在码值不一致处统计参考归一化值到最近半整数的最大距离。0 表示这些参考值都在中点，大于 0 表示至少一处偏离。仅有 scale 错误时为 `None`。同时打印 `max_scale_delta`。中点位置不能单独证明两条路径计算过程一致。

## CPU 验证

在 macOS arm64、PyTorch 2.16.0 上，按原探针 seed 47、batch 1、context 129、block 128、4 个 KV head、head size 256 构造缓存。未打补丁时，INT8 历史中有 344 个 K 和 351 个 V 的 BF16 位模式被解释为 NaN。缓存与其逐位相同的副本比较，原函数在 ND、HND 均误报。

补丁后，ND/HND × INT8/INT4 的 4 组副本比对通过。每组在历史和未用槽位各翻转一位，8 次均拦截。两组构造的 2/1024 码值差异仍触发原门槛，距离分别为 0 和 0.25。脚本仅为加载源码替代 arena 的精度列表依赖，不执行 NPU 写入。910B 的真实写入是否仍有错误需实机验证。

## 复现与回退

使用上述提交的独立 vLLM-Ascend 工作树，`MIXPRECISION` 指向本 PR 的 MixPrecision 检出。在该后端工作树根目录运行，Python 3.10+ 和 PyTorch 即可执行 CPU 校验。

```sh
set -eu
checks="$MIXPRECISION/mixed-kv-v035/append-checks"
git apply --check "$checks/append-checks.patch"
git apply "$checks/append-checks.patch"
python3 "$checks/verify.py" .
```

仅在应用补丁后，在原 910B 环境先定向复测失败的第二例。

```sh
python3 benchmarks/mixed_kv_append.py --device 0 --check-only \
  --batch-sizes 1 --contexts 129 --block-sizes 128 --layouts nd --precisions int8
```

另按 [#35 测试入口](https://github.com/wei0py/MixPrecision/blob/a8f78c472cf742149a06dfec6023db19ca89caf7/docs/资料/2026-12-29_mixkv-rsi-pr32-candidates.md) 的 C write-on smoke 取新的差异诊断，保留完整错误和实际版本。任一正确性检查失败时暂停完整计时。回退时在同一工作树运行 `git apply -R "$checks/append-checks.patch"`。
