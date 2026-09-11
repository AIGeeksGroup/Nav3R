# Experiment Design Correctness Audit

审计日期：2026-09-01

## 配对与控制

- baseline/correct/raw/coordinate/control 使用固定 selection identity 配对，避免按结果换样本。
- v182/v187/v189/v191 的在线权重固定为预选择 seed123；v189/v191 不重新训练。
- E1 只删除 v183 仲裁，adapter SHA、task adapter SHA、selection 和其余链路不变。
- E0 只改变指标计算，不生成或筛选新轨迹。
- E2 r1 缺失非随机，因此 fail-closed，不允许 complete-case 性能分析；clean r2 完全不复用 r1 记录，从 index 0 重跑 66/66。
- E2 clean r2 只改变地图提交时机：`defer_commit_until_translation` 改为 `every_observation`；selection、模型权重、质量门、v183、扫描、步数和指标口径保持冻结。

## 泄漏与 Oracle

- 初始 RGB-D 扫描不读取目标真实坐标，扫描动作计入轨迹。
- 目标输入为官方类别，不用目标坐标驱动 Oracle 最短路决策。
- E2 clean r2 及隔离诊断两组均记录 `goal_coordinates_used=false`；目标坐标也未传入 Habitat 低层控制。
- v182 checkpoint 选择发生在 official HM3D train/held-out-train 范围，正式 validation 不用于训练或选阈值。

## 统计

- 在线结果提供 episode 配对方向计数。
- 主结果同时给 episode-weighted 点估计和 scene-cluster/equal-scene bootstrap，减少少数大场景支配。
- E0 使用 100,000 bootstrap samples。
- v191 fresh320 与 full386 描述性并集分开，主结论优先 fresh320。
- E2 clean r2 额外给出 66 条逐 episode action trace 比对：65/66 底层动作完全相同；唯一分叉 episode 单独定位，禁止把 7 个高层浮点签名差异误写成 7 条轨迹变化。

## 仍然存在的设计限制

- v191 是新 episode，不是新场景；需要另外的 scene-pristine 测试才能支持场景级泛化。
- 只有 seed123 完成闭环在线测试；训练随机性的在线方差尚未直接测量。
- 当前成功来自融合、状态同步和仲裁的组合，不能把全部收益归因于单一重建模块。
- 计算开销较高，必须和效果同时披露。

结论：已完成实验的设计和分析符合其限定主张；超出限定范围的泛化主张被拒绝。
