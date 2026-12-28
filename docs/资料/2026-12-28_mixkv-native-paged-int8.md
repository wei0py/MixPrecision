# MixKV 原生分页 INT8 单层 A/B

vLLM-Ascend 候选 [`5390003`](https://github.com/wei0py/vllm-ascend/commit/5390003e7a6b5b3a39cb70d448ea54a2213b02a0) 位于 `mixkv/v0.35.0rc1-native-paged-int8`，基于融合读取修复 `e02037f`。配套 vLLM [`08bdd90`](https://github.com/wei0py/vllm/commit/08bdd9040dae60bc38b6ff925f0237a8b7ba62f3)。

这一步验证纯 INT8 原生分页 attention。线上 C8 后端与探针共用 NZ 页视图、当前 K/V 量化、写入和 FIA 调用。INT8 路径把实际压缩的页和静态 per-channel scale 传给 FIA。BF16 对照走原生 ND 分页。探针使用合成输入和单独校准样本，可以独立于模型服务运行。

用 `5390003` 和原来的配置启动 MixKV 服务时，BF16、INT8、INT4 仍走 `e02037f` 的请求级混批路径。原生 INT8 探针的数值、延迟与页占用单独记录。

## 已完成的整模对照

PR #27 测试的是 vLLM `08bdd90` 和 vLLM-Ascend `e02037f`。910B 上三档 smoke 在 FIA 前逐位校验通过，离线及 Pi Harness 均完成 28/28，成功数分别为 21/28、23/28。融合开关前后逐题输出 0 差异。关闭 trace 的 `burst-schedule` c4 从 20.74 提升到 24.95 tok/s，TPOT p95 从 196.8 变为 204.7 ms。`mixed-3way` 的 mixed 相对同轮 BF16 吞吐为 c4 29.9%、c16 28.2%。 [910B 实测报告](2026-12-28_mixkv-verified-fused-gather-910B.md)

## 先上 910B 跑算子 A/B

在 vLLM-Ascend checkout 使用 PR #24 的 CANN / torch / torch_npu 环境。同一张卡试跑两种页几何：

```sh
python benchmarks/paged_c8_decode.py \
  --device 0 --block-size 128 --batch-sizes 1 4 16 --contexts 512 2048 4096 \
  > native-c8-128.jsonl
python benchmarks/paged_c8_decode.py \
  --device 0 --block-size 640 --batch-sizes 1 4 16 --contexts 512 2048 4096 \
  > native-c8-640.jsonl
```

128 用来验证常用 C8 几何，640 对应 PR #24 所用 hybrid attention 的物理页大小。两轮使用同样的长度与页表构造口径。若 640 被 CANN 拒绝，记录报错和 128 的结果，优先核实物理页到 kernel 页的映射。默认形状是 16 个 Q heads、4 个 KV heads、head size 256。可用 `--heads`、`--kv-heads`、`--head-size` 匹配其他模型。确认 4096 跑通后，可用 `--contexts 8192 16384` 观察长上下文的带宽区间。

## 如何判读

- **正确性**。先用相同 INT8 codes 和 scales 生成 BF16 对照页，比较直接读取 INT8 与读取这些 BF16 页的结果。要求逐元素在 BF16 容差内、单请求最坏相对 L2 ≤3%，并抽查首末请求的稠密 FP32 参考。失败时脚本在计时前中止。与原始 BF16 的量化误差单列。
- **attention-only**。页已准备好，只有分页 attention。观察长上下文时 `event_speedup` 是否持续大于 1。
- **decode-step**。包含当前 K/V 量化、缓存写入和分页 attention。用 `event_speedup` 和 `wall_speedup` 判断写入是否抵消读收益。两档交替测量，预热与分配开销在计时之外。
- **显存**。记录两种页的实际张量字节数，静态 scale 字节单列。该数据衡量单层存储，可并发请求数还需整模验证。

探针为单层静态 C8，对照的质量误差来自合成数据。整模阶段还需验证 Qwen3.5-4B 的 K/V scale 校准、GDN 与 attention 页分配，以及 Harness 质量和同显存预算下的吞吐。36 项相关 CPU 单测通过，覆盖压缩写入、页表、数值拦截与既有 MixKV。910B 结果见 [实测报告](2026-12-28_mixkv-native-paged-int8-910B.md)。

## 910B 验收清单

- [x] 保存 128 和 640 页的结果，分别覆盖并发 1/4/16、上下文 512/2048/4096，共九组。默认形状下 18 组均被 CANN 拒绝：128 页报 `headDim 256` / `IFA GQA with KV NZ only support 128`，640 页报 `blockSize 640` / 不能大于 512。 [报告](2026-12-28_mixkv-native-paged-int8-910B.md)
- [ ] 确认每组先通过同量化值的数值对照，单请求最坏相对 L2 ≤3%。保存两种页字节数和 scale 开销。默认形状在计时前失败，未取得验收数据。
- [ ] 分别对比 `attention_only` 和 `decode_step` 的 `event_speedup` 与 `wall_speedup`。在同一张卡上复跑，核实长上下文的收益是否能覆盖量化与写入。默认形状未能计时。
- [x] `e02037f` 的三档逐位 smoke、离线和 Pi Harness、关闭 trace 的固定页 A/B 与 c4/c16 三档扫描已完成。 [PR #27](https://github.com/wei0py/MixPrecision/pull/27)
- [x] 若用 `5390003` 启动整模服务，只先补一次版本切换 smoke。用 `--mode int4 --optimize-decode --fuse-decode-kv` 确认同一纯 decode forward 的 `verified_fused_kv_layers=8` 和 `fia_calls=8`。本轮 smoke 通过，未出现差异，也未接入原生分页 INT8，因此没有重跑 Harness 和整模 A/B。 [报告](2026-12-28_mixkv-native-paged-int8-910B.md) · [混批回归命令](2026-12-28_mixkv-verified-fused-gather.md)
