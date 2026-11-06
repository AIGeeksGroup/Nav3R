# 原部署实际点簇实验复现

新远程目录：`runtime/publication/bare_understanding_actual_clusters_20261011_r1`。不覆盖任何旧实验。不要在已有输出目录重复运行控制器；复制完整依赖到新的同级目录、保持相对路径关系，使用新输出才能复验。

## 输入与依赖

- `bare_redo_und_readout_20261007_r1/`：SHA固定原`r4_proposal_replay_v1_1.py`及`components.json`、共同读取和记忆处理代码。components规定原Oct7权重与预处理；不替换新PTS2权重。
- `bare_redo_und_route_20261007_r1/`：原采集输入、真实物体标注、原候选支持点掩码和配对身份。通过原`route_index`选择完整有效记录，不任意取目录。
- `bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2/`：冻结1010状态panel及原完整部署输出；只读链接。
- 上述AABB包的`cluster_diagnosis_r1/replay_clusters.py`：对原PointProposer仅加入簇成员导出，不改变原返回值。
- `bare_understanding_point_overlap_20261011_r1/score_points.py`：参考点采样与评分基础函数；本轮没有使用该旧实验框选点结果。
- 原环境：`runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python`。GPU5仅纯Torch/PTv3，不创建Habitat仿真。

## 执行次序

1. `python -B run_pipeline.py`：冻结代码/组件/panel SHA，三回合烟测→全量180回合→验收→CPU评分。控制状态`status.json`，原固定指纹`freeze.json`。
2. `python -B audit_and_render.py`：独立从保存的两组实际点集合重新算距离与交并集、复算主表及10000次场景置信区间；生成36场景图片与核验JSON。不运行模型或GPU。
3. 保存`REPORT_ZH.md`并核对所列数值与`summary.json`、`delivery_r1/independent_audit.json`。检查图像文字和尺度，不把数值通过等同图像已检查。

## 原始输出

- `replay_full_r1/deployment.jsonl`：1461决策的原候选输出、选择、指纹。
- `replay_full_r1/clusters/`：被选中点簇的实际成员、编码点及成员索引；不是框内点。
- `scores_actual_r1/state_scores.jsonl`：1010状态评分及来源SHA。
- `scores_actual_r1/point_sets/`：每个状态两组实际点、真实参考点/实例标注、评分覆盖掩码。
- `scores_actual_r1/summary.json`：三个固定匹配距离、两种目标范围全部结果。
- `smoke_validation.json`、`full_validation.json`：输入和返回值验收。
- `delivery_r1/independent_audit.json`、`figure_index.json`、`figures/`：独立核验与36场景可视化。

本机只保存代码、报告、小JSON与图像；完整原始点云和权重保留远程。该包依赖上列原采集及部署包，不能声称单独三个脚本不需要原输入即可复现。原部署导航752回合的成绩引用原报告，不由本回放再生成。
