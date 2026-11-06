# E1+P1 同部署双理解评测（2026-10-09，r1）

## 固定条件与目标

使用导航 +3.86pp 的 Oct7 `s1_ft_v2`、原 pointsem、purity30 verifier、Platt、M5t09 记忆，不训练、不改部署。已有同状态采集覆盖36个场景、180回合、1010个阶段状态；这是已分析过的状态面板，新指标属于明确标注的补充/探索性评测，不冒称全新盲测。

两项评测共享一次忠实点云回放：

1. 类别条件化3D物体定位：Acc@3D box IoU≥0.25/0.50。
2. 连续类别条件化3D检测：AP/AR@3D box IoU≥0.25/0.50。

采用 ScanRefer / EmbodiedScan 常用指标，但HM3D目标类别允许多个实例，不等于完整复现唯一实例自然语言ScanRefer任务或完整EmbodiedScan基准。

## 不允许改变的实现

部署门控 theta_q=0.6、persist=2、相邻决策中心距离≤1m、decision_index≥4、q优于native Platt；无identity task head。不使用新的PTS2权重或采集规则。

定位readout中的原生物体argmax与实际导航object/frontier动作必须分别报告，不能把条件化定位readout称为完整导航策略。

点云框直接取原部署 `center_habitat` 与 `size_habitat`，中心是点均值，不是minmax中点，最小尺寸0.2m保持。AP置信度使用原Platt/verifier概率，不使用强制选择的+100 logit。所有候选与GT同一世界坐标系。

GT框必须从完整HM3D语义网格按实例合并得出；可见性来自同状态观测。禁止用部分可见GT点云的边界代替完整实例框。任何缺失GT实例必须明确计数并阻止完整评分，不能静默排除。

## 验收和阶段

新目录保留所有烟测尝试与错误。已进行IoU相同、相离、接触、包含、部分重叠、退化框6项测试和权重SHA、状态去重校验。

先验证一个场景的完整语义网格框提取，再单回合忠实回放，对照原R4 map SHA/step/count、点数、q与原R5门控。通过后冻结完整评测器的匹配、AP积分、去重、可见性及bootstrap规则，才进入批量评测。当前不存在正式性能成绩。

只在新包保存输出，不覆盖任何原结果，负结果也保留；不按观察到的成绩改变样本或口径。

## 资源与监督

按实时资源使用后四张卡；原R4明确将4/6/7保留给Habitat，因此本次PTv3烟测使用允许的GPU5并先查显存。不改原batch和编码配置。用户要求每20分钟监督一次，完成、故障或重要变化通知。

## 指标出处

- ScanRefer: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650205.pdf
- EmbodiedScan: https://tai-wang.github.io/embodiedscan/static/paper/EmbodiedScan.pdf
- Habitat 完整语义网格连通分量接口: https://aihabitat.org/docs/habitat-sim/habitat_sim.simulator.Simulator.html
