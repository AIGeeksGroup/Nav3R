# Experiment Table Necessity Audit

审计日期：2026-09-01

## 建议保留在论文主文

1. **v191 fresh320 STOP-aware 主表**：回答点云是否改善真实闭环导航，是核心证据。
2. **v189 精简因果表**：保留 baseline、correct、coordinate、raw RGB-D、PTv3-zero；证明收益不是一般扰动或不可归零旁路。
3. **v182 三种子小表或正文统计**：说明离线方向稳定，但不应占用过多篇幅。

## 建议放附录

- v187 66 条先验确认结果；
- v189 semantic-zero/shuffle 与三份 wrong-scene 详细指标；
- E1 no-v183 单变量消融；
- E0 延迟分位数；
- E2 clean r2 的 schedule 机制表（map commit、rotation-only commit、动作分叉与零二值收益）；
- v191 full386 描述性并集；
- E2 r1 历史失败审计。

## 不应进入结果表

- E2 r1 的 48/66 部分记录；
- E3/E4 的空表或计划数值；
- E5 seed42/777 的任何推测性能。

结论：主文用两张核心表即可建立“效果 + 因果”逻辑，其余移至附录以保持叙事清晰。
