# MixKV tasks

首份为分母。saved% 计入全部任务，正值表示节省。lower95pp 是独立任务假设下的保守下界，重复 ID 不计算。offline 只作回归。#50 合集仅读 local24_serial。

| report | type | difficulty | n | completed | success | success% | lost | gained | Δpp | lower95pp | mean_s | p95_s | saved% | both_ok | both_ok_time× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4-holdout-B0 | local-agent | ALL | 160 | 160 | 127 | 79.375 | 0 | 0 | 0 | — | 4.9813 | 10.529 | 0 | 127 | 1 |
| M4-holdout-B0 | local-agent | easy | 40 | 40 | 40 | 100 | 0 | 0 | 0 | — | 0.84181 | 3.5432 | 0 | 40 | 1 |
| M4-holdout-B0 | local-agent | hard | 96 | 96 | 78 | 81.25 | 0 | 0 | 0 | — | 7.7887 | 10.667 | 0 | 78 | 1 |
| M4-holdout-B0 | local-agent | medium | 24 | 24 | 9 | 37.5 | 0 | 0 | 0 | — | 0.65089 | 1.5125 | 0 | 9 | 1 |
| M4-holdout-routed-trace-off | local-agent | ALL | 160 | 160 | 124 | 77.5 | 3 | 0 | -1.875 | -4.7745 | 5.8885 | 10.856 | -18.212 | 124 | 1.1361 |
| M4-holdout-routed-trace-off | local-agent | easy | 40 | 40 | 40 | 100 | 0 | 0 | 0 | -7.2158 | 2.6185 | 5.7764 | -211.05 | 40 | 3.1105 |
| M4-holdout-routed-trace-off | local-agent | hard | 96 | 96 | 78 | 81.25 | 0 | 0 | 0 | -3.0724 | 8.1234 | 11.026 | -4.2981 | 78 | 1.0203 |
| M4-holdout-routed-trace-off | local-agent | medium | 24 | 24 | 6 | 25 | 3 | 0 | -12.5 | -29.227 | 2.3985 | 3.4092 | -268.5 | 6 | 3.8315 |
