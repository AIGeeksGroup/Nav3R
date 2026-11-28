# 补充说明 2：在确认规则 C 下重新选择 M1 / M2（仅用 train；2026-10-07，写于全量数据和任何结果之前）

**授权依据**：用户批准了 PLAN_REDO_ZH.md 中"M1/M2 只用 train、沿用原逻辑"的安排，并确定以标准 SR@0.10 作为选参指标。

**脚本**：`select_stop_params_v2.py`。

- 输入是 `confirm_select.json` 中采纳的规则 C，可能是 C0。
- 与 `cf_confirm_eval_v2_1.py` 使用同一批记录和同一套 S2 切分。

## 与原脚本 `bare_analysis4_stop_rules_offline_20260919_r1/select_stop_rule_params_half0_v1.py` 的差异（仅限已定事项）

| 项目 | 原来 | 现在 |
|---|---|---|
| 数据 | val E1 983（旧协议），half0 | 修正协议后的 train600 bare 采集；SELECT = S2 training + selection 场景，CONFIRMATION 只报告 |
| 轨迹 | 完整的 E1 轨迹 | 截断在 C 的（反事实）STOP 处 |
| logit | 由 `details.ground_logits` 按最近候选重新推算 | 记录中每步的 `current_target_logit`，即 runner 的 M1/M2 门实际读取的值：冻结的 MTU3D ground logit，取被选中的候选 |
| logit 网格 | [-inf] 加上全部 983 个回合物体步 logit 的第 10–70 百分位（half1 泄漏进来了） | [-inf] 加上**仅 SELECT 集**物体步 logit 的第 10–70 百分位 |
| M1 指标 | StopSR@0.25 | 标准 SR@0.10；打平时依次比 StopSR@0.25、SPL、网格顺序 |
| follower 报错时的几何 STOP | 忽略 | runner 会改成转身并重新决策，离线无法精确评估，因此在所有指标上记为失败，并报告次数 |
| M2 | 在 E1 STOP 上取"取消的正确 STOP ≤ 2%"的最大网格值 | 规则不变，用 C 下的 STOP（不加 M1），SELECT 集 |

以下各项保持不变：
- τ 网格 {0.75, 1.0, 1.25, 1.5}；
- 百分位档位；
- goal_pick 的定义：目标与官方目标物体中心的 3D 距离 ≤ 1.0 m；
- 2% 规则；
- M1 一律取网格最优，与原来一样，不设 CI 门。

## 报告内容

- best 相对"不加 M1"的配对差，以及按场景聚类的 CI，在 SELECT 和 CONFIRMATION 两个集合上分别给出。
- M2 在两个集合上取消的正确 STOP 与错误 STOP 的计数。
- 输出 runner 的 stop flags，供后续闭环直接使用。
- 如果 best 在 SELECT 集上不优于"不加 M1"，会如实向用户报告，但不自动更改规则。

## 不在本阶段处理

head arm 的 θ_D 和 θ_q 依赖新训练的头，在各自的流水线里另行确定。
