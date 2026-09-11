# 实验缺口与最小执行集

## 必须完成

1. E0：对 v191 fresh320 三臂逐条重算 `StopSR/StopSPL@0.25`、`Prox/ProxSPL@0.25`，并验证旧字段 byte/exact-formula 一致。
2. E1：同一 66 条 selection 的 `correct_no_v183`，先 2 条 smoke，再 66 条正式运行。
3. E3：从既有记录提取延迟，并对固定 12–24 条做峰值内存 profiling。

## 推荐完成

4. E2：同一 66 条 selection 的 `every_observation` schedule 单变量消融。

## 有余力时

5. E4：冻结六通道权重下，只替换第六 confidence 通道内容的推理敏感性。

## 不在本轮实施

- 调 STOP 距离或成功阈值；
- 重新训练 Raw RGB-D adapter；
- 新建 OVON/VLN-CE/真实机器人 benchmark；
- 为追求正结果改样本、模型、权重或选择规则。

采用通用 ML/engineering 报告清单：数据来源与划分、方法与唯一变量、硬件、运行规模、原始证据、失败处理、统计区间和限制均需明确。
