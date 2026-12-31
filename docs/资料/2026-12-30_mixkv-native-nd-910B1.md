# 910B1 混合 KV 的容量、短序列整模和分页单层对照

2026-12-30。暂按达到 BF16 的 1.40×（16K、32K）和 1.25×（短序列）比较。整模未达标。若按净提升 140% 和 125% 理解，目标为 2.40× 和 2.25×，同样未达标。[计时和容量数据](2026-12-30_mixkv-native-nd-910B1.jsonl) 中的 capacity、short、nd 分属三项独立实验，不能将收益相乘。

沿用[八卡部署与补丁](2026-12-29_mixkv-8x910B1.md)，CANN 9.1.1，Ray 分配单卡实例，未启用 `VLLM_BATCH_INVARIANT`。整模使用 Qwen3.5-4B、vLLM `mixkv/v0.35.0-int4@08bdd90`、Ascend `mixkv/v0.35.0rc1-verified-fused-gather@e02037f` 和 MixPrecision mixkv/steady-bf16 `2d72aa7` 两个补丁。此次[脚本](../../dataset/mixkv-perf/run_context_bench.py)和[单层补丁](../../patches/ascend-339544b-mixed-nd.patch)在 mixkv/steady-bf16 `9c2714a`（未推送）。没有更新服务默认配置。

## packed 准入通过

12 月 26 日用 128 估算容量时，hybrid 实际页长为 640，未能超过全 BF16 页数。此次把测试长度计算对齐到 640。相当于 16 个 BF16 页的预算下，两档接纳 18 个逻辑页（27/32 单位），三档接纳 19 页（49/64 单位），均无中途降档。两次各观察到 12 个纯混合 decode forward，每个精度执行 8 层，每步共 8 次 FIA。各请求生成 16 token。只验证超出 BF16 页数后的准入与执行，未测最大容量或整卡 HBM 降幅。

在应用上述两补丁的 Ascend 仓库运行，M 指向模型。两档改为 `--mode int8` 并去掉 `--packed-int4`。

```bash
export MIXKV_ROW_IO=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
python tests/e2e/nightly/single_node/model_runner_v2/mixed_kv_smoke.py \
  --model "$M" --mode int4 --packed --packed-int4 --check-capacity \
  --capacity-block-size 640 --optimize-decode --log capacity.log
```

## 320 token 输入的整模吞吐

每档并发预热一次生成 4 token，随后强制每请求输出 64 token，取三轮输出 tok/s 中位数。计时覆盖 generate，包括预填充和解码。三档按 BF16、INT8、INT4 循环，QDQ 仍占 BF16 页。eager、同步调度、关闭前缀缓存，最大长度 2048，最多 64 请求，显存比例 0.5。与前次长上下文配置不同，跨轮变化不能归因于单项优化。三组各自独占不同的卡，未做跨卡轮换。

| 并发 | BF16 | 固定页混批 | 分页 QDQ |
| ---: | ---: | ---: | ---: |
| 4 | 51.39 | 41.61 | 48.88 |
| 16 | 203.38 | 160.96 | 191.24 |
| 32 | 384.14 | 305.81 | 356.94 |
| 64 | 673.96 | 545.52 | 640.12 |

```bash
export MIXKV_ROW_IO=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
for mode in bf16 mixed qdq; do
  python dataset/mixkv-perf/run_context_bench.py --model "$M" --mode "$mode" --short-sweep
done
```

## 原生分页单层探针

在 Ascend [mixkv/v0.35.0rc1-probe-paged-int8-nd@339544b](https://github.com/wei0py/vllm-ascend/commit/339544b0f1641b114903d344a8d1fe8fe95c9cd5) 应用单层补丁，等价于本地 `codex/mixed-nd-910b1@a5e5b96`（未推送）。复用前述已编译扩展。每个 640-token 页映射为 5 个 128-token 子页。BF16 和 INT8 各有独立存储池，Triton 融合量化与写入，FIA 分组直接读取。4 个 BF16、12 个 INT8 时，K/V 张量字节数比全 BF16 少 37.5%，另计静态 scale 和倒数共 8192 字节。未计表、临时张量及其他模型开销。

```bash
PYTHONPATH="$PWD:$PYTHONPATH" python benchmarks/mixed_nd_decode.py \
  --context 32768 --high 4 --grouped --uniform --graph
```

随机输入，16 个请求，16 个 Q 头、4 个 KV 头、头维 256。下表计当前 token 写入和单层 attention，12 次预热，交替计时 4 轮，每轮 60 次，取耗时中位数。倍数为同模式 BF16 耗时除以候选耗时。预先分组，未计排序、恢复原序、投影、MLP、预填充或工具调用。静态图固定页槽与长度，改变 query 后两次回放与 eager 逐元素一致。

| 等长上下文 | BF16 eager µs | 4+12 eager µs | 4+12 eager | 4+12 静态图 | 8+8 eager |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | 292.0 | 711.9 | 0.410× | 0.492× | 0.415× |
| 16384 | 844.2 | 820.4 | 1.029× | 1.029× | 0.783× |
| 32768 | 1646.4 | 1507.0 | 1.092× | 1.090× | 0.798× |

去掉 `--uniform` 后各请求依次少 0、32、64、96 token，循环四次。4+12 在 16K/32K 每层重排为 0.901×/1.063×，预分组为 1.030×/1.085×。改用 320-token 子页降至 0.946×/0.985×。32K 纯 INT8 的融合写入使单层从 2112.5 降到 2049.8 µs，单独读取仍需 2037.9 µs。分组大小和读算子需要一起优化。

等长、预分组、128 子页，BF16 请求数依次为 0、1、2、4、8、12，余下为 INT8。16K eager 倍数依次为 0.948、0.861、0.839、1.029、0.783、0.986，32K 为 0.946、0.881、0.847、1.092、0.798、1.043。将 INT8 每次调用限制为 4 条（`--group 4`），纯 INT8 在 32K 提到 1.065×，4+12 反而降至 1.026×。精度比例与调用粒度都影响收益，不能按节省的字节数线性外推。

40 组单层检查均通过。INT8 最新行清零后重新写入，与参考量化字节完全一致。全部请求与同量化值 BF16 attention 对照，最大相对 L2 为 0.375%，首尾请求另与稠密 FP32 参考比较。该误差未计入量化本身的精度损失。数据中 graph、ratio、splitg 使用等长输入，final、extra、small 使用错长输入。read 只读，step 包含写入，graph_step 为静态回放，均以 µs 计。

单层最优收益仍低于目标。长序列下一步应检查分组后 FIA 的并行利用率，短序列应先定位整模 BF16 调度和线性层耗时。原生 ND 尚未接入整模，当前长序列整模证据仍是前次固定页的 0.627× / 0.493×。本轮未测生成质量、Agent 成功率或端到端耗时。
