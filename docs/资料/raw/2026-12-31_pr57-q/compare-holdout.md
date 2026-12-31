# MixKV tasks

首份为分母。saved% 计入全部任务，正值表示节省。lower95pp 是独立任务假设下的保守下界，重复 ID 不计算。offline 只作回归。#50 合集仅读 local24_serial。

| report | type | difficulty | n | completed | success | success% | lost | gained | Δpp | lower95pp | mean_s | p95_s | saved% | both_ok | both_ok_time× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0-holdout | local-agent | ALL | 168 | 168 | 152 | 90.476 | 0 | 0 | 0 | — | 0.3309 | 0.77972 | 0 | 152 | 1 |
| B0-holdout | local-agent | easy | 56 | 56 | 56 | 100 | 0 | 0 | 0 | — | 0.29404 | 0.69313 | 0 | 56 | 1 |
| B0-holdout | local-agent | hard | 56 | 56 | 47 | 83.929 | 0 | 0 | 0 | — | 0.36298 | 0.78491 | 0 | 47 | 1 |
| B0-holdout | local-agent | medium | 56 | 56 | 49 | 87.5 | 0 | 0 | 0 | — | 0.33569 | 0.7768 | 0 | 49 | 1 |
| I2-holdout | local-agent | ALL | 168 | 168 | 153 | 91.071 | 0 | 1 | 0.59524 | -1.7674 | 0.35118 | 0.83743 | -6.1271 | 152 | 1.0646 |
| I2-holdout | local-agent | easy | 56 | 56 | 56 | 100 | 0 | 0 | 0 | -5.209 | 0.33755 | 0.84162 | -14.799 | 56 | 1.148 |
| I2-holdout | local-agent | hard | 56 | 56 | 48 | 85.714 | 0 | 1 | 1.7857 | -5.209 | 0.37925 | 0.83654 | -4.4828 | 47 | 1.0493 |
| I2-holdout | local-agent | medium | 56 | 56 | 49 | 87.5 | 0 | 0 | 0 | -5.209 | 0.33672 | 0.83107 | -0.30936 | 49 | 1.0038 |

