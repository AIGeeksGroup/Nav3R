# 同一次输出内的标准AABB修复复现

## 目录关系

本目录属于`bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2`，是失败全量跨进程验收之后的新隔离评分包，不覆盖其父目录结果。

远程父目录保留完整180回合回放、1461个决策sidecar、原SHA冻结、失败状态、完整诊断、同输入单例对照。原先的`bare_understanding_iou_e1p1_20261009_r1`仍保留旧成绩和GT。数据、权重和完整sidecar不下载本机。

`replay_full_r1`、`panel.json`、`gt_boxes_glb_v3`、`metrics_v1.py`、`PREREG_METRICS_ZH.md`为父目录只读复用链接。恢复到其他机器时须保留这些依赖路径或创建同样链接；只有本机代码目录而没有远程数据并不构成独立可运行数据包。

## 复现步骤

1. 核对父目录原`preregistration_freeze.json`和本目录`same_run_freeze.json`中的代码及输入SHA。
2. 核对`same_run_validation.json`和父目录`same_input_diagnostic_r1`：完整面板/GT/回放检查与真实GPU同输入原方法对照通过，但父目录跨进程严格等价性仍未通过。
3. 在全新输出目录执行`run_score_pair_v2.py`。使用远程`runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python -B`，需要numpy；只占CPU，无训练和导航重跑。
4. 分别检查`scores_mean_v2`、`scores_bbox_v2`的summary/per_scene/paired_episode/state_metrics及scorer_freeze。
5. `paired_comparison.json`给出同一次输出内三组成绩、bbox-minus-mean场景聚类bootstrap CI、两阈值rescue/harm以及1010状态独立IoU重算误差。

运行脚本拒绝覆盖已经存在的评分目录和日志。请勿直接在已有完成目录重跑。对完整回放的重新生成可使用父目录`replay_aabb_v1.py`，但CUDA重算可能不逐位相同，因此应重新形成同次配对而不能混用不同回放的两组成绩。

## 判读限制

本轮仅改评测框中心，不改变导航执行。分数高低都不证明导航指标变化。旧轮次成绩单独对照，同次几何修复结论不要求也不冒称跨进程地图完全复现。不得以同输入单例返回一致就宣称所有浮点非确定性已排除。所有正负结果应保留，既有面板属于探索性而非新盲测。
