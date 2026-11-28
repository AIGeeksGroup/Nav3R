# P1 verifier v3 预注册（build-ver3，2026-10-08，冻结于任何模型训练之前）

## 0. 依据与范围

- **用户批准**：2026-10-08 "重做 verifier"（方法变更）。
- **数据范围**：只用 train600（S2 三个分区全部 600 回合）。**不读 val 的任何文件。**
- **规则**：
  - 不使用类别专用规则；类别 one-hot 作为模型输入、由模型学到的类别差异是允许的；
  - 不手写任何类别阈值；
  - 只读已有文件，新文件只写在本包 `bare_redo_verifier_v3_20261008_r1/`。

## 1. 已知诊断（写本文件前已经看到的结果，全部是 train）

- **现 verifier 的行为**（mlp_hand_ptv3，purity30，`verifier_v2_1_purity30`）：
  - 实际上是"大小/置信度先验"；
  - 被拒的纯簇与被接受的纯簇纯度相近（0.68 vs 0.72），但更小（812 vs 3738 点）、S1 mean p 更低（0.79 vs 0.94）；
  - q 中位数 0.38 vs 0.94；
  - 把 PTv3 输入置零，AUROC 几乎不变（0.885 vs 0.887）；
  - 损失集中在 tv_monitor 和 plant。
- **E1+P1 一阶反事实**（held-out train = S2 selection + confirmation，184 回合）：
  - 实际 θ 0.6 / persist 2：net +10（+5.4 pp）；
  - 完美 verifier（S1/聚簇不变）：+21（+11.4 pp）。
  - 全 600 回合时：training 分区 net +25（verifier 在该分区是样本内），完美上界 47。
- **θ 选择噪声大**：86 个 selection 回合上大量打平，差 1–3 个回合。
- **理解读出的口径**：要求单实例占比 > 50%（分母含未匹配点）；verifier 训练用的是 purity30。
- **v2_1 训练细节**：3 个 seed 的最优 epoch 都是 1（共 40 个），说明很快过拟合。

**冻结前已完成的事**（都不涉及训练，也没有看到任何 v3 指标）：
1. 写了 `v3_extras.py`、`v3_stream_rows.py`；在 2 个回合上 smoke，结果与官方行逐簇一致（PTv3 编码不确定带来的差异 < 0.05）。
2. 全量行流已在 GPU 5 上启动，输出 `runs/rows_v3`。
3. 身份检查 I1 已通过（见 §7）。
4. fold 划分（I3）已打印，只有回合/场景计数。
5. `v3_crossfit.py --smoke-shuffle-labels`：在当时已发布的 83 个回合上，用置换后的训练标签跑通全流程（交叉拟合、反事实、门、最终重拟合），只检查代码路径。输出在 `runs/smoke_crossfit_shuffled`，其中的指标按构造没有意义，也没有查看。

## 2. 数据

- **行**：`runs/rows_v3`，由 `v3_stream_rows.py` 生成。
  - 回放、prepare、编码、S1、部署聚簇（τ 0.5、minpts 30、0.10 m、前 16 簇）、hand 特征和 purity 标签，与 `p1_stream_rows_v2_1.py` 逐行相同；
  - 写入器和 schema 也相同，可用 `p1v2_1_rows.load_rows` 读取；
  - 另外附加 v3 字段：决策级 `v3d`，簇级 `v3`。
- **为什么两种 verifier 都在新行上比较**：PTv3 编码不确定，新行与 `rows_m5t09_v2_1` 不会逐位相同。为保证同一数据，B0 和 v3 都在 `rows_v3` 上评估。
- **bare 结果**：`bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json`，口径 C0、`success_010m`。
- **P_raw**：固定沿用 `verifier_v2_1_purity30/calibration.json` 的 MTU3D Platt（a 0.35738，b −1.16430）。它只有 2 个参数，拟合于 training 分区，对所有臂相同，不重新拟合。

## 3. 标签

| 标签 | 定义 | 地位 |
|---|---|---|
| **purity30** | 簇内属于本回合任一目标实例的点占比 ≥ 0.3，分母为全部簇点 | **主标签**：导航反事实的 rescued/broken 就按它判定，训练目标与评估口径一致 |
| sing50 | 单个目标实例的点占比 > 0.5，分母含未匹配点（与理解读出一致） | 次要，只报告 |

**不用软目标**：反事实结果是二值的，软目标排序与它不必一致。sing50 版本用来估计"对齐读出口径"会不会损失导航 net，供负责人决定理解侧用哪个模型。

## 4. 特征（80 维工程特征 + 1088 维簇均值 PTv3）

所有特征在部署时都能得到，只用当前和过去的决策；GT 只用于标签。

| 组 | 维数 | 内容 | 部署依赖 |
|---|---|---|---|
| A | 22 | 部署 v2_1 hand：mean/max/分位 p、log n、log n_hi、排序后的 extent、底/顶/中心高度、到相机的 xz 距离、是否与候选框重叠、到最近候选的距离、目标类 one-hot | 现有 |
| B | 17 | S1 七类 softmax 的簇均值（6 个目标类 + other）、目标类为 argmax 的点占比、归一化熵、最强混淆目标类的均值、margin 的 q10/q50、p_goal 在 0.5–1.0 五个区间的直方图 | P1 内部 |
| C | 13 | PCA 形状（linearity / planarity / scattering、法向和主轴的竖直度、√λ1）、5 cm 体素数、包围盒体积、密度；shell（簇体素 26 邻域中的非簇点）：相对规模、p_goal 均值、p_goal > 0.3 占比、argmax 为目标的占比 | P1 内部 |
| D | 8 | 地图观测：log 置信度的均值与 q10、log1p 观测次数、log1p 年龄中位数、本步刚观测的占比；最后一次观测时相机到点的距离（均值、最小、q90） | 需要把地图数组和每次 merge 的相机位置接入 P1 |
| E | 6 | 决策上下文：rank、log 全部簇数、本簇占高于 τ 点的份额、相对最大簇的规模、log 决策序号、log 编码点数 | P1 内部 |
| F | 6 | 时序：过去决策中中心距离 ≤ 1.0 m 的簇。包括：匹配到的过去决策数（log1p）和占比、紧邻的连续匹配长度、匹配簇的最大 mean p 和最大 log n、log1p(距首次匹配的决策数) | P1 保存每回合历史 |
| G | 8 | 与 MTU3D 的关系（部署重叠规则：\|c − ctr\| ≤ 半尺寸 + 0.15）：重叠候选数、MTU3D argmax 候选是否重叠、重叠候选中最高 logit 的排名比例、与最高 raw logit 的差距、该 logit 的 P_raw、本决策 P_raw(best)、到 argmax 候选中心的距离、log 真实候选数 | 现有（P_raw 本来就用） |
| H | 1088 | 簇均值 PTv3 特征 | 只用于 MLP 臂 |

**不用 verifier 自身过去的 q 作时序特征**：那会形成两级堆叠，交叉拟合下有泄漏风险。时序证据改用 S1 统计量。

## 5. 模型与臂

| 臂 | 地位 | 模型 | 输入 | 标签 |
|---|---|---|---|---|
| **B0** | 现配方（对照） | 原 `r1_train_verifier_v1.train_mlp`（字节相同的副本），超参不变 | A + H | purity30 |
| **V3G** | **主臂** | sklearn HistGradientBoostingClassifier（log_loss，lr 0.05，max_iter ≤ 600，max_leaf_nodes 15，min_samples_leaf 20，l2 1.0，无内部 early stopping，random_state 0）；迭代数取 early-stop fold 上 AUROC 最大者（打平取最少迭代），按该迭代数重拟合 | A–G | purity30 |
| V3M | 次要 | 同 B0 的 MLP | A–G + H | purity30 |
| V3E | 次要 | V3G 与 V3M 的概率平均 | | |
| HGB_A | 消融 | HGB | 只用 A（分离模型族效应） | purity30 |
| V3G_noX | 消融 | HGB，逐组去掉 B / C / D / E / F / G | | purity30 |
| V3G_s50 | 次要 | HGB | A–G | sing50 |

**参考行**（不参与门）：
- DEPLOYED_v2_1：已部署权重原样推理。对 training 分区是样本内，所以只看 S2 sel/conf 上部署格 0.6/2 的结果。
- PERFECT：q = purity30。

**选择 HGB 作为主臂的理由**：
- 约 5.5k 个簇行、80 维表格特征，梯度提升最稳健；
- 确定性；
- 不依赖 PTv3 高维分支（诊断显示现 MLP 几乎不用它）。

主臂事先固定为单一臂，次要臂不参与门，因此没有多重比较问题。

## 6. 交叉拟合

**fold 划分**（每个场景只属于一个 fold）：
- fold 0：S2 selection 场景（20 个场景，86 回合）；
- fold 1：S2 confirmation 场景（24，98）；
- fold 2–4：S2 training 的 101 个场景。按排序后用种子 20261008 置换，再按回合数贪心均衡分配，结果为 32 / 32 / 37 个场景、138 / 139 / 139 回合。

**外层**：对每个 fold k，用其余 4 个 fold 训练。
- 内层轮换 4 次：每次用 3 个 fold 训练、1 个 fold 做 early stopping（MLP 选 epoch，HGB 选迭代数），依据都是 AUROC；
- MLP 每次轮换跑 seed 42 / 123 / 777；
- fold k 上的 OOF q = 全部成员（HGB 4 个，MLP 12 个）概率的平均；
- MLP 的 mu/sd 只在各成员自己的训练行上计算。

这样每个簇、每个回合都得到 out-of-fold 的 q。

## 7. 反事实与 θ × persist 选择

**语义**：与 `p1_theta_q_e1p1_v1.py`（E1+P1，无规则 D）完全相同。
- 每个决策取前 16 簇中 q 最大者；合格条件为 q ≥ θ 且 q > P_raw；
- persist 半径 1.0 m；
- 插入只在决策序号 ≥ 4 时生效；
- 第一次生效的插入决定结果：rescued = bare 失败且 purity30；broken = bare 成功、非 purity30 且 i < n − 1；
- covered = 每个决策都有行。

**身份检查 I1（已通过，冻结前完成）**：`v3_identity_check.py` 在官方 `rows_m5t09_v2_1` 上用部署的 v2_1 verifier 运行本引擎，复现 `theta_q_e1p1.json` 的全部 528 个计数（16 格 × 3 分区 × 11 项），差异为 0；n_decisions_record 也与记录一致。

**网格**：θ_q ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95} × persist ∈ {1, 2}。

**选择规则**（事先固定）：
1. 可选格需满足：至少 1 次首次触发，且首次触发精度（purity30）≥ **0.90**，精度在参与选择的回合上计算；
2. 另有一个 NONE（不插入，net 0）始终可选，打平时视为 θ = +∞；
3. 取 net 最大的格；打平时先取较高的 θ_q，再取 persist 2。因此 net ≤ 0 时选 NONE。

**两种估计**：
- **plain**：在全部 600 个 OOF 回合上选格。这是最终部署格，但估计值偏乐观。
- **nested**（门的统计量）：对每个外层 fold k，用其余 4 个 fold 的 OOF 回合按同一规则选格，再应用到 fold k，最后汇总 600 个回合。这样 θ 的选择本身也是 out-of-fold。

## 8. 改进门（主臂 V3G 对 B0，nested）

| 条件 | 内容 |
|---|---|
| G1 | Δnet = net(V3G) − net(B0) ≥ **+6** 个回合（600 回合的 +1.0 pp） |
| G2 | 配对场景聚类 bootstrap（145 个场景，10,000 次，种子 20260919，95% 百分位）CI 下界 > 0 |
| G3 | V3G nested 首次触发精度 ≥ 0.90 |

**判定**：三条全满足为 PASS，否则 FAIL，并写明未满足的条件。

**+6 的依据**：held-out 上实际与完美上界之差约 11/184，按比例推到 600 回合约 35；+6 约等于弥合差距的 1/6，是可以察觉的最小有意义改进。

这个 bootstrap 以各 fold 已选定的格为条件，不在重抽样里重新选格。

## 9. 报告（不参与门）

- **簇级 OOF**：AUROC（全部、决策 ≥ 4、分类别）；recall 0.5 / 0.8 时的精度；按大小分档的纯簇/非纯簇 q 中位数（检验大小先验）；MLP 臂在 PTv3 置零时的 AUROC；对 sing50 的 AUROC。
- **决策级**：在有纯簇的决策中 top-1 为纯簇的比例；在无纯簇的决策中 max q ≥ 0.6 的比例。
- **回合级**（每个臂，plain 和 nested 都报）：rescued / broken / net / 触发数 / 首次触发精度，按 fold 组和类别分；
  - 全网格；
  - plain 选格的 bootstrap 稳定性（2,000 次，每次重新选格）；
  - sing50 首次触发精度（理解口径的代理指标）。
- **对照**：PERFECT 上界（persist 1 / 2）；弥合比例 = (V3G − B0) / (PERFECT − B0)，persist 取 V3G plain 格的值；DEPLOYED_v2_1 在部署格的结果（与官方 +10 对照）。
- **消融和次要臂**：都只作描述，不作结论选择。

## 10. 最终模型

- 无论门是否通过，都在全部 600 回合上重拟合 V3G：5 次轮换（4 个 fold 训练、1 个 fold early stopping），取 5 个成员的平均。
- 写出 `final/verifier_v3_final.pkl`（含特征名、分组、成员、θ/persist、Platt、来源）和 `final/theta_v3.json`。格取 plain 选格。
- 门的判定决定是否建议部署。部署需要实现在线特征（D 组的地图接线、F 组的历史），并经负责人批准。

## 11. 可重跑性

- 新点云流水线（build-pts2：合入扫描帧、深度 10 m）产出新采集后：
  1. 用 `run_v3_rows.sh` 设定 RUN_GLOB / GT / BB / HEAD / COMMON / ROWS，生成新行；
  2. 用 `v3_crossfit.py --rows <新行> --out <新目录>` 按同一协议重跑。
- 所有常量都在 `v3_common.py`。
- 新数据上的门和选择沿用本文件的规则。

## 12. 完整性检查

| 检查 | 内容 | 状态 |
|---|---|---|
| I1 | 引擎复现 e1p1 | 已通过 |
| I2 | 新行覆盖 600/600 回合，M0 sha 逐决策一致（行流中断言）；与官方行的簇数一致率和 purity30 一致率只报告（编码不确定，不设门） | 待行流完成 |
| I3 | 每个场景只属于一个 fold；fold 0/1 分别等于 sel/conf | 已检查 |

## 13. 披露

- **特征设计不是盲的**：特征组是在看过上述 train 诊断（funnel-use、diag-train）之后设计的。交叉拟合和固定协议能减轻、但不能消除这种设计偏差。val 未被使用。
- **偏离的处理**：冻结后如果发现脚本错误，修复后写附录，披露修改内容，以及修改前是否看过结果。
