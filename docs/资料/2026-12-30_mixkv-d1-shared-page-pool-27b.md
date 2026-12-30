# PR #44：D1 共享页池与 27B 显存预算

日期：2026-12-30。对应 [PR #44](https://github.com/wei0py/MixPrecision/pull/44) 的「D1 与 27B」任务，起点为 A1 分支 `02e457e`。本轮完成 D1 物理页按需映射、回收和回退预留的 CPU 实现与单测，以及基于官方配置的 27B 显存预算模型；**尚未接入引擎，也没有 27B 实机数据**。

## 提交

| 仓库 | 分支 | 提交 | 状态 |
| --- | --- | --- | --- |
| vLLM | `mixkv/v0.35.0-int4` | `08bdd9040dae60bc38b6ff925f0237a8b7ba62f3` | 未修改 |
| vLLM-Ascend | `goal/pr44-d1-shared-page-pool` | `1ca8239`（基于 `02e457e`） | 已推送远端 |
| MixPrecision | `goal/pr44-d1-27b-budget` | 本报告所在分支 | 已推送远端 |

## D1 共享页池实现

新增 `vllm_ascend/core/mixed_kv_page_pool.py`：

- 沿用 `MixedKVArena` 的单元几何（BF16 页 2 单元，INT8 页 1 单元）和逻辑块地址更新方式。一个 640-token 管理块包含 5 个 128-token 算子页；只有已经收到 token 的子页才映射物理单元，不再按全部 BF16 页预分配 INT8 ND 页。
- 每个逻辑块记录格式、物理单元、有效长度和 `scale_ref`。逻辑块地址输出和 `take_updates()` 可刷新 worker 侧地址表。
- chunked prefill：原生 INT8 请求的 BF16 prefill 页是临时页；在请求最后一个 prefill 分块完成前一直保留，`finish_prefill()` 才能解除。归还还要求管理块已封口且 `inflight == 0`（设备读写在 `begin_access`/`end_access` 之间）。释放的物理单元可立即被新逻辑块复用。
- 封口与回收：转换只在管理块封口后执行。BF16→INT8 可复用每页第一个单元并持有其余 BF16 单元，待 `release_reclaim()` 确认设备同步后才归还；若有兄弟子页仍引用待回收单元则拒绝回收。也支持分配新 INT8 单元再回收整对 BF16 单元。
- 回退预留：`try_reserve_fallback()` 在首写前按最大上下文预留 INT8→BF16 所需增量单元（每个活跃 128-token 子页 1 单元）；预留不足返回 `False`，调用方在写页前选旧 BF16 布局。INT8→BF16 转换优先消耗所属请求的预留；预留不足时转换原子失败，不留下半映射。
- 全 INT8 契约：每个活跃 128-token 子页映射为单个连续 ND 单元，且必须带尺度引用；不复用 packed 多单元字节平面。`verify_int8_contract()` 校验该布局、尺度引用以及临时 BF16 页已释放。

### CPU 验证

命令（在测试机使用 `mixkv-env-int4` 环境，`CAND_ASCEND_ROOT` 指向本分支）：

```bash
CAND_ASCEND_ROOT=<vllm-ascend> python3 run_candidate.py -m pytest -q \
  tests/ut/attention/test_mixed_kv_page_pool.py \
  tests/ut/attention/test_mixed_kv_memory_budget.py
```

结果：`13 passed`（页池 8 项、预算 5 项）。同轮回归 `test_mixed_kv.py`、`test_mixed_kv_a1_a2.py`、`test_mixed_kv_native_c8.py`、`test_packed_mixed_kv.py` 与该两项合并共 `67 passed`。

| 单测覆盖 | 结果 |
| --- | --- |
| 按需 INT8 映射与 ND 尺度契约 | 0 token 不占单元；127/128/129 token 分别只映射 1/1/2 个子页；不出现多单元 packed 平面 |
| 640 管理块 / 128 算子页边界 | 639 token 为 5 个子页、尾页 127；640 自动封口；第 641 token 进入下一管理块 |
| chunked prefill 历史保留 | 满块已封口但请求还有后续 chunk 时不能释放；未完成设备访问时不能释放；最后 chunk 加同步后释放临时 BF16 页并复用 |
| BF16→INT8 转换回收 | 复用或新分配两种映射；转换后旧 BF16 单元在同步前继续占用；同步后释放且可被新块使用 |
| 回退预留 | 预留不足时首写前走 BF16；预留单元不被其他请求占用；INT8→BF16 按预留补齐；预留不足时转换失败且块保持原状 |
| 等预算容量压力模型 | 4100 单元下固定双份最多 10 个 16k 请求（163,840 token）；全 BF16 16 个（262,144 token）；D1 稳态 INT8 32 个（524,288 token）。16 个 16k 请求流式 prefill 峰值 2304 单元、稳态 2048 单元，无耗尽；随后 30 个 256-token 短请求峰值仍 2304 单元、稳态 2108 单元 |

该容量模型是 CPU 单元模拟，计入 640/128 页几何和 BF16/INT8 单元比；未计入 scale、对齐、GDN 状态、地址表、通信缓冲、图池和临时工作区，不能当作 910B 实测容量。

## 27B 显存预算

模型为官方 [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json)，快照 `81a287ca484a5e71148f5beb7f367bb5286d70f9`。官方元数据共 27,781,419,504 个参数（BF16 参数约 51.75 GiB，文件 55,563,149,033 字节）。64 层中 16 层全注意力、48 层线性注意力；全注意力 24 个 Q 头、4 个 KV 头、头维 256。按 Qwen3Next 分片规则，TP2 每卡 12 Q / 2 KV 头，TP4 为 6 Q / 1 KV 头，TP8 为 3 Q / 1 KV 头（KV 头复制）。

预算计算器为 `vllm_ascend/core/mixed_kv_memory_budget.py`，可用官方 `config.json` 重算：

```bash
CAND_ASCEND_ROOT=<vllm-ascend> python3 run_candidate.py \
  -m vllm_ascend.core.mixed_kv_memory_budget --tp 2 4 8 --json
```

假设 16 个请求各驻留 16,384 token（共 262,144 token，无前缀共享），每卡 32 GiB 示例预算。下表为**单卡有效载荷**，权重按参数字节理想均分，未计页对齐、scale、GDN 状态、HCCL/图工作区、激活临时空间和权重分片不均：

| TP | 每卡 Q/KV 头 | 权重 GiB | BF16 KV | 仅 INT8 KV | 固定双份 KV | BF16 合计 | INT8 合计 | 双份合计 | 32GiB 余量（BF16/INT8/双份） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 / 2 | 25.87 | 8 | 4 | 12 | 33.87 | 29.87 | 37.87 | −1.87 / 2.13 / −5.87 |
| 4 | 6 / 1 | 12.94 | 4 | 2 | 6 | 16.94 | 14.94 | 18.94 | 15.06 / 17.06 / 13.06 |
| 8 | 3 / 1 | 6.47 | 4 | 2 | 6 | 10.47 | 8.47 | 12.47 | 21.53 / 23.53 / 19.53 |

结论：

- **TP2 在 16×16k 的 BF16 或固定双份负载下超出 32 GiB 预算**；纯 INT8 有效载荷约 29.87 GiB，只剩约 2.13 GiB，必须先实测权重残差、scale、GDN、HCCL 与图工作区是否装得下。缩到 8×16k BF16 后余量约 2.13 GiB，同样需要留运行时余量。
- **TP4 是优先样例**：BF16 合计约 16.94 GiB，理论余量约 15.06 GiB。是否覆盖长请求和运行时开销仍须实机验证。TP8 继续降低权重占比，但每卡 KV 不再随 TP 减半，并增加通信，收益需实机比较。
- 这是 BF16 权重预算；FP8 权重同时受 MixKV 权重未量化限制和并行/兼容性限制，另行验证，不能直接套用本表。
- 当前节点可见 4 张 Ascend 910B4（每张 32 GiB），但本地没有 Qwen3.5-27B 快照，也没有进行 27B 多卡加载或显存实测；实际容量按最紧张的 rank 判定。

### D1 对 27B 预算的影响

固定双份按 BF16 页与等页数 INT8 页同时常驻估算（A1 当前做法约为 BF16 载荷的 1.5 倍）。D1 按需映射 INT8 页、封口后归还临时 BF16 prefill 页，各阶段单卡 KV 载荷（16×16k）：

| TP | BF16 | 仅 INT8（D1 稳态） | D1 prefill 峰值（BF16 临时页 + INT8） | D1 回退预留（INT8→BF16 增量） | D1 INT8 + 回退预留 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 8 | 4 | 12 | 4 | 8 |
| 4 | 4 | 2 | 6 | 2 | 4 |
| 8 | 4 | 2 | 6 | 2 | 4 |

- 稳态纯 INT8 只保留一半 BF16 载荷；但 chunked prefill 期间仍需 BF16 临时页，最长请求的 prefill 峰值仍应按 BF16 临时页加 INT8 页计。
- 若保留 INT8→BF16 回退能力，需要同时预留与 INT8 载荷相等的额外单元，使总 KV 预算回到 BF16 载荷水平；无法预留时必须在首写前选择 BF16 旧布局。

最大可驻留 token（仅扣除理想权重后的 KV 余量，未扣除运行时开销）：

| TP | BF16 | 仅 INT8 | 固定双份 | D1 INT8 + 回退预留 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 200,754 | 401,508 | 133,836 | 200,754 |
| 4 | 1,249,330 | 2,498,660 | 832,886 | 1,249,330 |
| 8 | 1,673,241 | 3,346,482 | 1,115,494 | 1,673,241 |

原始数字见 [2026-12-30_pr44-d1-27b-budget.json](raw/2026-12-30_pr44-d1-27b-budget.json)。

## 未做与下一步

- 后续单卡实机接入、物理页复用、取消/抢占/预留 fallback 与等显存对照见 [D1 单卡实机报告](2026-12-30_mixkv-d1-live-910B.md)（`goal/pr44-d1-live` `9032182`）。
- D1 页池**尚未接入**现有 `_native_c8_pages` / A1 生命周期和调度器下发的地址表（本 CPU 阶段）。[#47](2026-12-30_mixkv-pr44-a1-recovery-a2-screen.md) 已验证单卡 A1 故障恢复，可先接入单卡 BF16/INT8 分配和 FIA 页表，取消全量 sidecar 预分配。扩展至 TP2 前还需验证全组恢复。
- 尚未在 910B 上验证释放的 BF16 物理页被新请求复用，也未做长短交错/突发流的真实容量与延迟验收。
- 尚未下载或加载 Qwen3.5-27B，也未测 TP4 原生 BF16 图、27B KV 分片和每卡峰值；当前只有官方配置上的预算推算与 CPU 页池单测。
