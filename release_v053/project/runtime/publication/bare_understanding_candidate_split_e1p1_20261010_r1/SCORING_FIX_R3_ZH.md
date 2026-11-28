# 旧组几何框与置信度字段配对修复

R2 全量验收已通过 180 回合、1461 决策、1010 面板状态、36 场景，逐条 M0、GT、高分辨率及 native 一致性通过；原记录回滚 4 次全部精确复现，无新增。

评分前旧 `score_split.py` 误将只有框几何的 `legacy_bbox_winner` 整体当作含 q 的 winner，触发 KeyError。原仪器化刻意仅导出几何框，q 保存在同一行 `legacy_winner` 和 `legacy_audit.proposals[winner]` 中。

隔离修复 `score_resume_r3.py` 要求两处 q 完全一致，只把这个已保存 q 与对应 AABB 几何配对。新拆分组保留自己实际重新前向的 q，不复制旧组 q。指标、权重、门槛、样本和回放不变。

新评分放到 `scoring_r3/`，此前 `full_status.json`、`resume_status_r2.json`、评分器及全部失败日志原样保留。新进度 `score_resume_status_r3.json`。完成后使用该新目录中的 `scores_mean_v2`（旧标准 AABB）和 `scores_bbox_v2`（新拆分）比较。
