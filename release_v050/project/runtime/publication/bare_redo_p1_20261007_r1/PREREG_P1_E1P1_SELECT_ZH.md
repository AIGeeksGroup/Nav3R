# P1 无身份头（E1+P1）配置选择 预注册（build-p1，2026-10-08，写于运行 persist=2 之前）

## 背景

- **用户决定（2026-10-08）**：论文的主对比改为"MTU3D + P1"对"MTU3D"。两个臂都不用身份头、规则 D 和 M1/M2。
- **E1+P1 的做法**：P1 直接插入 bare MTU3D 的候选集合。停止逻辑只用 C0 确认。
- **本文件只做的事**：在 train 上为这个无头设定选 (θ_q, persist)。
- **组件全部沿用，不重新训练**：
  - S1：`runs/s1_ft_v2`
  - verifier：`runs/verifier_v2_1_purity30/verifier_mlp_hand_ptv3.pt`
  - Platt：`runs/verifier_v2_1_purity30/calibration.json`
  - 行数据：`runs/rows_m5t09_v2_1`（M5t09 replay）

## 规则（事先固定）

**反事实**：在 bare 轨迹上做一阶反事实。因为部署臂本身就是 bare 加 P1，这里的基线就是 bare。

**结果来源**：
- bare 结果取自 `bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json`，口径 `success_010m`；
- 要求 `confirm_rule.adopted` = C0；
- 被评估的 identity 必须齐全。

**触发条件**（部署语义，E1 无头）：在决策 i，从前 16 个簇里取 verifier q 最大者。满足以下全部条件时称为"合格"：
- q ≥ θ_q；
- q > P_raw(真实候选里最大的原始 logit)；
- 没有规则 D veto。

**持续性 persist**：与 `PointProposer` 完全一致。
- 合格提议在连续决策上重复出现，且中心距离上一决策的合格中心 ≤ 1.0 m 时，streak 加 1；否则 streak 重置为 1。
- 不合格的决策不更新 streak，但会让下一决策的"连续"判断失败。
- streak ≥ persist 的决策执行插入。
- 插入只有在决策 index ≥ 4 时才生效；index ≤ 3 的插入不起作用，记为 inert，继续往后找。

**结果判定**：第一次生效的插入决定结果。
- rescued：bare 失败，且该簇满足 purity30；
- broken：bare 成功，该簇不满足 purity30，且 i < n − 1；
- covered：每个决策都有对应的行。

**网格**：θ_q ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95} × persist ∈ {1, 2}。

**选择规则**：
- 在 S2 **selection** 分区上取 net = rescued − broken 最大的格子；
- 打平时先取较高的 θ_q，再取 persist 2；
- confirmation 只报告。

**额外报告，不参与选择**：
- 每格的首次触发精度（purity30）、触发数、inert 数、P_raw veto 数、等待持续性的次数；
- selection net 的场景聚类 bootstrap（10,000 次，种子 20260919，95% 百分位 CI）；
- confirmation 网格；
- 诊断：按类别和按情境分组的首次触发精度。

## 披露

**写本文件前已知的结果**：负责人转告了 v2_1 规则 D 关闭敏感性分析中 persist=1 的 selection net：

| θ_q | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| net | +3 | +2 | +3 | +3 | +2 | +3 | +3 | +2 |

按打平规则，persist=1 时会选 0.9。

**尚未看到的结果**：persist=2 的任何数字。

**规则来源**：规则本身由负责人给定，build-p1 没有根据已知数字改动。
