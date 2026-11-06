# 预注册：固定状态"实际点簇"理解实验扩样本（EXT360）

负责人，2026-10-11 约 20:10 UTC，写于任何新回合采集之前。依据：用户 2026-10-11 要求"理解实验样本太少，补一下"。

## 1. 要复现的结果

原实验 `bare_understanding_actual_clusters_20261011_r1` 已在 36 场景、180 回合、1010 状态（661 个目标可见）上得到：
- 主口径：同类别目标表面平均点重合度（10 cm）。MTU3D 31.19%，MTU3D+点云 33.58%，差 +2.39 pp，95% CI [+1.03, +4.13]。
- 局限：这 180 回合在多轮理解分析中被反复使用，属于事后探索结果。

本次在**从未用于理解分析的新回合**上做一次确认性复现。

## 2. 固定部署（不改）

- Oct7 `s1_ft_v2` 的 E1+P1 部署：backbone、pointsem、verifier v2_1 purity30、calibration 均不变。
- 门控不变：M5t09；θ_q 0.6；persist 2；半径 1 m；decision ≥ 4；q > native Platt。
- 组件文件为 `bare_redo_und_readout_20261007_r1/components.json`（sha 已固定）。
- 不训练、不调参、不改选择规则。

## 3. 新回合选择（只依据 identity，与结果无关）

- 来源：`selection1000.json` 去掉原 `selection180.json` 的 180 个 identity，剩 820 个。
- 每场景选 10 个，共 360 回合。算法与 E7X 规则（`bare_paper_metrics_20260929_r1/make_e7x_package.py:29-54`）相同：
  - 每场景按类别轮转；
  - 每类候选池按 identity 排序后用 `random.Random(20261011)` 打乱；
  - 场景顺序按 sha256("20260915:"+scene_id)。
- 只改每场景数量（10）、来源集合和种子。
- 状态：每回合全部 label slot 状态，与原面板相同：10 个动作时段，每段第一个自然决策；早/中/晚按动作数 <100 / <200 / 其余划分。

## 4. 采集与回放（与原实验相同代码，只改路径、数量和断言）

- 路线采集：`bare_redo_und_route_20261007_r1` 的副本，放在新包 `bare_und_route_ext360_20261011_r1`。流程为 und_route 臂 → label_v3_2 → gt_cloud_v2_1 → validate → cleanup；只用 GPU 4/6/7。
- 实际点簇回放与评分：`bare_understanding_actual_clusters_20261011_r1` 的 `replay_actual.py` / `score_actual.py` 副本，放在新包 `bare_understanding_actual_clusters_ext360_20261011_r1`；回放在 GPU5（只跑 PTv3 / torch）。
- 指标代码只改路径、数量断言和场景数，指标定义一字不改。
- 新回合的旧 sidecar 交叉校验不存在，改为本次回放的内部一致性校验：
  - M0 SHA / step / count；
  - 无点云替换时 native = deployed；
  - 同输入仪器化前后返回值一致。

## 5. 主要分析（只做一次）

- **主指标**：新 360 回合中目标可见状态上的同类别目标表面平均点重合度（10 cm 匹配、5 cm 参考体素），MTU3D+点云 − MTU3D。
  - 计算方式与原 `score_actual.py` 完全相同：pooled totals / counts。
  - CI 用场景 multinomial 权重 bootstrap，10,000 次，seed 42。
- **判定**：95% CI 下界 > 0 才算复现成功。否则如实报告"未复现"，不再追加样本、不换口径。
- **次要指标**（全部报告，不择优）：
  - 同类别选点正确比例（precision）、找全比例（recall）、重合度 >25% 和 >50% 的状态比例；
  - 单实例口径的同组指标；
  - 5 cm / 15 cm 敏感性；
  - 新旧合并 540 回合的结果；
  - 分类别、分阶段的描述性结果。
- 与导航主结果、主动理解扩样主指标一起报告 Holm 校正（3 个主假设）。

## 6. 披露

- 场景仍是开发中用过的 36 个 val 场景，新的只是回合和状态，不是全新盲测。
- PTv3 编码器跨进程不完全确定，本次回放是一次实现。
- 采集中间帧（observed_frames）在验收通过后按原流程删除；保留 inflow、标签、GT 点云、点集等论文需要的记录。
