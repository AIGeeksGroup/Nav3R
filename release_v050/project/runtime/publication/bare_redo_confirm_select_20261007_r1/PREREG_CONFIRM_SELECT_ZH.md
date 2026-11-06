# 预注册：通用 STOP 确认规则的选择（重做阶段 C，仅用 train；2026-10-07）

本文件在 train600 采集完成之前、任何变体结果出来之前写定。sha 见 `sha256_prereg_confirm_select.txt`。

## 授权与已定决策

用户 2026-10-07 已确定：
- 确认规则采用通用、与类别无关的形式，所有 arm 共用，参数只在 train 上选。
- B 机制采用 B-a + B-b 两项修复。
- 选参指标为标准 SR@0.10，打平时依次比 StopSR@0.25、SPL。
- 新规则只有在按场景聚类的 CI 下界 > 0 时才采纳，否则保留 C0。

总方案见 `reports/redo_20261007/PLAN_REDO_ZH.md`，配方见 `recipes/recipe_select.md` 第 C 节。

## 数据

- 记录来自 `bare_redo_train_capture_20261007_r1/runs/cap_train_chunk*/` 中所有 complete 的记录。
  - 按 identity 去重，重复记录必须一致。
  - 必须正好覆盖 `selection_train600.json` 的 600 个回合；缺任何一个就不运行。
- 采集协议：
  - 修正后的深度、每次决策前的扫描、重新烘焙的 navmesh；
  - 确认规则 C0，B-a + B-b；
  - 不加 M1/M2（bare 轨迹）。
- 场景切分使用 S2（`ptv3/bare_v182b_scene_split_S2_20260919.json`），不改动：
  - **SELECT 集**：training + selection 场景（121 个场景，约 502 个回合），只在这里做选择；
  - **CONFIRMATION 集**：confirmation 场景（24 个场景，约 98 个回合），只报告，不参与选择。

## 方法：离线精确反事实（`cf_confirm_eval_v2.py`）

**规则代码不重写。** 直接从部署用的 runner 入口 `redo_runner_entry_v1.py` 中原样截取 `_nav3r_confirm_geom` 和 `_nav3r_confirm_match` 执行。

**为什么是精确的：**
- 网格里每个变体都至少和 C0 一样宽松，因此在同一条决策序列上，变体的计数在每个决策处都 ≥ C0 的计数。
- 不加 M1/M2 时，计数只在"到达物体"分支里起作用：计数 ≥ 2 就 STOP，否则做一次验证转身。决策层的逻辑（回退、B-a、重选）都不依赖计数。
- 所以，在变体第一次于某步给出 STOP、而记录在该步是验证转身之前，变体的轨迹与记录完全相同。这个 STOP 的结果可以从记录直接算出：
  - 转身不改变位置，所以 DTG 就取该步的 `evaluation_only_dtg_m`；
  - 路径长度取此前所有位移之和；
  - SPL 用官方公式计算。
- 其他任何形式的分歧在理论上都不可能出现。一旦出现，就报错停止，不剔除任何回合。

**identity 门（必须先通过）。** 用 C0 逐步重放，必须逐项复现记录中的：
- 每个决策的计数和 clause；
- B-a 的"靠近失败目标"判定，以及回退标志；
- 每个导航步的计数和验证转身；
- STOP 所在的步；
- final DTG、路径长度、Success@0.10 和 SPL。

任何一项不一致，整个阶段都停下来诊断。

## 网格（16 个变体，加上参照 C0）

| 变体 | 规则 | 参数 |
|---|---|---|
| radius | 距离 ≤ r | r ∈ {1.5, 2, 3, 4, ∞} |
| box | C0，或新中心落在旧框 + δ 内（或反过来） | δ ∈ {0, 0.25, 0.5} |
| overlap | C0，或 xz 框重叠 + 2δ | δ ∈ {0, 0.25, 0.5} |
| halfdiag | 距离 ≤ max(1.0, k × 半对角线) | k ∈ {1, 1.5, 2, 3} |
| memid | C0，或同一个 MTU3D 记忆 index（记忆 < 400 个物体） | 无参数 |

## 选择规则与采纳门（写定，不再更改）

1. **主指标**：SELECT 集上的标准 SR@0.10，即 STOP 且 DTG < 0.10 m（到全部官方视点）。
2. **选出 best**：取 SELECT 集上 SR@0.10 最高的变体。打平时依次比：
   - StopSR@0.25；
   - SPL（0.10 m 口径）；
   - 改变的回合更少（更接近 C0）；
   - 网格顺序。
3. **采纳门**：在 SELECT 集上计算 best − C0 的逐回合配对差，用按场景聚类的 bootstrap 求 95% 百分位 CI（10,000 次，seed 20261007）。
   - 只有 CI 下界 > 0 才采纳 best；
   - 否则保留 C0。
   - 同时报告场景符号翻转检验的 p 值（200,000 次），仅作描述，不作门。
4. **CONFIRMATION 集**：报告所有变体，以及 best 在这里的配对差和 CI，只作报告，不改变上面的采纳结论。
5. **之后的流程**：
   - 采纳的规则（或 C0）以 `NAV3R_CONFIRM_RULE` 的形式写入后续 M1/M2 选择和全部闭环 arm 的 provenance；
   - M1/M2 在所选规则下重新选择（另行写定）。

## 已知局限（事先说明）

- 在同一个 SELECT 集上既选 best 又检验 CI，存在"赢家诅咒"偏差。这是用户已批准的设计；CONFIRMATION 集的结果作为独立参照一并报告。
- 只在 bare (E1) 轨迹上选择。对 head arm（M1/M2）而言，同一规则的效果可能不同，会在闭环中报告。
- 不允许做任何与类别相关的调整。

## 产物

- `confirm_identity.json`；
- `confirm_select.json` 和 `.md`：每个变体在 SELECT / CONFIRMATION / all 上的 SR@0.10、StopSR@0.25、SPL、MTU3D SR、改变的回合数（以及其中的成功数），以及 best 和采纳结论。

所有产物都很小，不产生缓存。
