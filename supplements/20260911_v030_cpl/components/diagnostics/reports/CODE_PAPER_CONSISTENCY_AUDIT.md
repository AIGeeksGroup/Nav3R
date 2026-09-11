# Code–Report Consistency Audit

审计日期：2026-09-01

本审计把当前中文阶段报告视作论文实验段落的候选来源。

| 报告概念 | 代码/字段 | 一致性 |
|---|---|---|
| 严格 Stop-SR@0.25 | `derive_row` 生成 `stop_sr_025_strict` | 一致 |
| proximity-only 0.25 m | `prox_025_leq` | 已与 STOP-aware 分名 |
| 场景聚类统计 | E0/E1 `scene_equal_weight` + 100k bootstrap | 一致 |
| v182 layer3→layer4 注入 | 恢复包 code snapshot 与动态注入审计 | 一致 |
| v183 单变量删除 | E1 preregistration、treatment chain audit | 一致 |
| v186 状态提交 | `defer_commit_until_translation` | 一致 |
| 冻结权重 | adapter/task SHA 和 frozen integrity audits | 一致 |
| E2 单变量 schedule | r2 treatment=`every_observation`；control=`defer_commit_until_translation` | 66/66 完整结果与机制计数一致 |
| E2 r1 失败 | r1 `performance_interpretation_allowed=false` | r1 部分结果未并入 r2 |

特别修正：旧报告的 `success_025m` 不再直接写作没有限定词的 “SR@0.25”；当前主报告将其标为 proximity，并将 E0 `stop_sr_025_strict` 作为主口径。

结论：已完成实验的实现字段、机器结果和阶段报告表述一致。
