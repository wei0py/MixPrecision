# MixKV tasks

首份为分母。saved% 计入全部任务，正值表示节省。lower95pp 是独立任务假设下的保守下界，重复 ID 不计算。offline 只作回归。#50 合集仅读 local24_serial。

| report | type | difficulty | n | completed | success | success% | lost | gained | Δpp | lower95pp | mean_s | p95_s | saved% | both_ok | both_ok_time× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q60-holdout-B0 | local-agent | ALL | 24 | 24 | 22 | 91.667 | 0 | 0 | 0 | — | 1.5691 | 1.7465 | 0 | 22 | 1 |
| q60-holdout-B0 | local-agent | hard | 24 | 24 | 22 | 91.667 | 0 | 0 | 0 | — | 1.5691 | 1.7465 | 0 | 22 | 1 |
| q60-holdout-I2A | local-agent | ALL | 24 | 24 | 22 | 91.667 | 0 | 0 | 0 | -11.735 | 1.5865 | 1.7709 | -1.1086 | 22 | 1.0116 |
| q60-holdout-I2A | local-agent | hard | 24 | 24 | 22 | 91.667 | 0 | 0 | 0 | -11.735 | 1.5865 | 1.7709 | -1.1086 | 22 | 1.0116 |

