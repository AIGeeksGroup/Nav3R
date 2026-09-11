# 补做实验预运行与资源审批

审批依据：用户于 2026-08-31 明确要求参考 `NEW_EXPERIMENTS_PLAN_20260831_ZH.md` 补做论文实验，并要求最终交付完整实验目录。用户同时限定：代码等下载本地；数据和权重仅在远程集中整理。

| 实验 | 支持的论文问题 | 必要性 | 预计耗时 | 计算资源 | 新 episode | 远程新增空间 | 外部下载 | 决策 |
|---|---|---:|---:|---|---:|---:|---|---|
| E0 STOP-aware + latency 重分析 | 闭合 0.25 m 指标口径；给出 P50/P95 | 必须 | 5–10 分钟 | 远程 CPU | 0 | <100 MB 派生结果 | 无 | 已批准 |
| E1 no-v183 smoke | 验证单变量移除与记录契约 | 必须 | 10–20 分钟 | GPU7，2 条 | 2 | 约 1–3 GB（含视频） | 无 | 已批准 |
| E1 no-v183 formal | recovery/abstention removal | 必须 | 1.5–3 小时 | GPU4–7，66 条 | 66 | 约 20–60 GB | 无 | 已批准 |
| E2 every-observation smoke | 验证 schedule 单变量变化 | 推荐 | 10–20 分钟 | GPU7，2 条 | 2 | 约 1–3 GB | 无 | 已批准 |
| E2 every-observation formal | translation-gated commit 消融 | 推荐 | 1.5–3 小时 | GPU4–7，66 条 | 66 | 约 20–60 GB | 无 | 已批准 |
| E3 memory profile | 在线资源开销 | 推荐 | 30–90 分钟 | GPU4–7，12–24 条×2 | 24–48 | 约 5–20 GB | 无 | 已批准 |
| E4 confidence sensitivity | 连续 confidence 内容敏感性 | 可选 | 30–90 分钟 | GPU4–7，33 个重建序列×3 干预 | 0 导航轨迹 | 约 5–15 GB | 无 | 有余力时执行 |

## 数据与许可门

本轮不下载或重新分发任何外部数据。只使用远程机器上已有、此前已用于正式实验的 HM3D/Habitat 资产和既有模型。HM3D、权重、raw JSONL 与视频不进入本地交付目录。

## 不允许的事后修改

- 不修改 v182/v183 权重、任务头、STOP 阈值、500 步预算和 12 步扫描。
- 不根据结果删除 episode、重选 selection 或调整显著性口径。
- E1 只允许切换 v183 active-class-safe 开关；E2 只允许切换 update schedule。
- 失败、异常、视频缺失和超时按预注册规则计入并单独报告。
