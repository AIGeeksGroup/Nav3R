# 论文补实验诊断

## 研究问题

论文验证实时 RGB-D 经 ZPlusM/Stream3R 状态同步重建、冻结 PTv3 编码和候选局部 layer3→layer4 融合后，能否改善冻结 MTU3D 的 ObjectNav 闭环导航。

## 已有主证据

- v182：离线三种子候选局部点云融合证据。
- v187/v189/v191：seed123 同一权重的闭环 ObjectNav、因果消融和 320 条新 episode 扩展面板。
- v191 fresh320 已归档 baseline/correct/raw_rgbd 各 320 条、链路审计、视频审计和原始 JSONL。

## 当前论文风险

1. headline `SR@0.25m` 实际是 MTU3D-compatible proximity 指标，不要求 STOP；需要从 raw action trace 补算真正 STOP-aware 0.25 m。
2. v183 active-class arbiter 是关键保守机制，但没有直接 removal。
3. `defer_commit_until_translation` 是最终实现的一部分，但没有单变量 schedule 对照。
4. 现有 raw 记录可以重算延迟，但缺少峰值 CPU/GPU memory。
5. 本地复现包轻量化后没有 raw JSONL；必须用远程清单与 SHA 闭合溯源。

## 贡献类型

主要贡献属于工程系统与方法/模型结合：系统贡献是可回滚、状态同步的在线重建链；模型贡献是冻结 PTv3 候选局部点云 token 对冻结 MTU3D 的早期融合。补实验应优先支持指标定义、关键机制消融和资源开销，而不是新增不兼容 benchmark。
