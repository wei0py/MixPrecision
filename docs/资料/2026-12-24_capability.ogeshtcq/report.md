# vLLM 能力探测

模型 `Qwen3.5-4B`，TP=1。
状态 `partial`。
原始日志位于 `mixkv/out-feilian-capability/capability.ogeshtcq`。

| 请求 KV dtype | 阶段状态 | 引擎配置日志 | 实际写读 dtype | 短 / 跨块 | 错误码 |
| --- | --- | --- | --- | --- | --- |
| auto | decoded_unverified | — | — | passed / passed | — |
| int8_per_token_head | decoded | int8_per_token_head | int8 | passed / passed | — |
| fp8_e4m3 | short_failed | fp8_e4m3 | — | failed / — | 161002, EZ0020 |
| int4_per_token_head | short_failed | int4_per_token_head | — | failed / — | 161002, EZ0020 |

`decoded_unverified` 表示连续解码已通过，实际 KV dtype 仍需后端 trace。
长上下文和 prefix 复用探测见 `report.json` 的 `probes` 字段。
