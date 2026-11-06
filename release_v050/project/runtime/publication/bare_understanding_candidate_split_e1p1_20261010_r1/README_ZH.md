# 候选引导实例拆分实验：执行与核验入口

本目录为新实验，旧结果不覆盖。完整设计见 `EXPERIMENT_PLAN_ZH.md`。

## 执行

远程目录：`runtime/publication/bare_understanding_candidate_split_e1p1_20261010_r1`。
使用原 `physbench-objectnav-mtu3d` Python 环境。

1. `python -B run_pipeline.py --phase smoke`：固定三回合烟测、代码/协议 SHA 冻结。
2. 确认 `smoke_validation.json` passed 后，`python -B run_pipeline.py --phase full`：GPU5 全量回放，自动验收及 CPU 双臂评分。

控制器禁止重复启动同一阶段、禁止覆盖回放与评分目录。运行中不修改已冻结脚本。

## 输出命名

沿用固定评分器的历史文件名，避免改动原指标实现：

- `scores_mean_v2`：当前同输入 **旧点云标准 AABB**，不是旧均值中心框。
- `scores_bbox_v2`：当前同输入 **新候选拆分 AABB**。
- 两者的 baseline 应完全相同。

各自有 `summary.json`、`per_scene.json`、`paired_episode.json`、`state_metrics.jsonl` 和 `scorer_freeze.json`。
`score_split.py` 的 arm 映射明确固定；旧评分器原文件与 SHA 保留。

## 完成后必须核验

180 唯一回合、36 场景、1010 冻结状态、无样本删除；M0/GT/高分辨率/异常验收通过。
原生候选与旧缓存逐位相同；同输入旧方法仪器化与未经仪器化原方法相同。
所有子簇 q 重新前向；裁剪至少保留 95% 子簇点；碎片丢弃、裁剪与预算截断量有显式审计。
从逐状态输出独立复算主表、rescue/harm 和 baseline 一致性，再报告新对 baseline 与新对旧点云的场景聚类区间。

这是已有状态面板上的探索性理解实验，不是新增 ObjectNav 闭环，也不保证正增益。q 是原冻结类别纯度 verifier 的输出，不能宣称已经完成框质量重标定。
