# 理解侧读出 v1.2（主终点：原始 MTU3D+P1 − 原始 MTU3D）结果报告

**状态**：`DIAGNOSTIC_NOT_ENDPOINT`（以下数字不是预注册终点结果）

- components：`/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_readout_20261007_r1/components.json`（sha256 `e9884f0924e8541f…`）
- 采纳的记忆策略：M5t09；无头分支 θ_q* = 0.6，persist* = 2（半径 1.0 m，序号 ≥ 4；e1p1 状态 `PLACEHOLDER_CODE_TEST_ONLY`）
- 原预注册（身份头）分支：θ_D = -2.452245521545417；θ_q = 0.3
- 统计：场景簇 bootstrap 10000 次（种子 20261007），场景符号翻转 200000 次（种子 20261008）

## 1. 验收门

| 门 | 结果 | 值 |
|---|---|---|
| components FINAL | 通过 | FINAL |
| complete episodes >= 175/180 | **未通过** | 16 |
| R4 covers every complete episode | 通过 | 16/16 |
| M0 replay map sha 100 % (every decision of every R4 episode) | 通过 | 16/16 episodes |
| R5 state-match asserts A1-A11 on every slot state | 通过 | 0 |
| e1p1 overlay FINAL (theta_q* / persist* from the train-only selection) | **未通过** | PLACEHOLDER_CODE_TEST_ONLY |
| GT cloud quality: 0 degenerate clouds and GT-vs-label-v3 dominant-instance agreement >= 0.9 | 通过 | {'degenerate_states': 0, 'agreement': 0.9940520446096655, 'candidates': 4035, 'states_checked': 67, 'positive_target_share_median': 0.8923} |
| previous-decision add-on covers every R4 episode (M0 replay ok) | 通过 | 16/16 |

## 2. 排除情况（只按技术原因）

| 子集 | 原因 | 回合数 |
|---|---|---|
| e7x | included | 8 |
| e7x | no_complete_record | 136 |
| val36 | included | 8 |
| val36 | no_complete_record | 28 |

## 3. 终点

| 终点 | 估计 [95% CI]，符号翻转 p | 状态 / 回合 / 场景 | 前者好 / 后者好 | 因排除去掉的状态 |
|---|---|---|---|---|
| 主终点：E7X，原始 MTU3D+P1[采纳记忆, θ_q*, persist*] − 原始 MTU3D（对称单实例 > 50%） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 0 | - |
| 敏感性 1：旧的非对称口径（proposal 任意实例 ≥ 0.5，无支撑下限） | +7.69 pp [+0.00, +16.67]，p = 1.0000 | 13 / 7 / 2 | 1 / 0 | - |
| 敏感性 2：任意实例 ≥ 0.6（双方，支撑 ≥ 50） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 0 | - |
| 敏感性 3："已观察"只算 MTU3D 输入帧 | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 0 | - |
| 次要：180 回合合并（含 val-36） | -7.69 pp [-23.68, +0.00]，p = 1.0000 | 39 / 15 / 10 | 0 / 3 | - |
| 次要：原始 MTU3D+P1[M0] − 原始 MTU3D（E7X） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 0 | - |
| 次要（原预注册主终点）：idhead+P1[采纳] − idhead（E7X） | -7.69 pp [-14.29, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 1 | - |
| 次要：idhead − 原始 MTU3D（E7X） | +7.69 pp [+0.00, +16.67]，p = 1.0000 | 13 / 7 / 2 | 1 / 0 | - |
| 次要：idhead − 原始 MTU3D（合并） | +2.56 pp [+0.00, +7.50]，p = 1.0000 | 39 / 15 / 10 | 1 / 0 | - |
| 描述：原始+P1，采纳记忆 − M0（E7X） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 0 | - |
| 描述：主对比只取 val-36 | -11.54 pp [-32.14, +0.00]，p = 1.0000 | 26 / 8 / 8 | 0 / 3 | - |
| 描述：旧的原始+P1 规则（无序号、无持续条件）− 原始（E7X） | -7.69 pp [-14.29, +0.00]，p = 1.0000 | 13 / 7 / 2 | 0 / 1 | - |

**主终点判定**：（非终点运行，不作判定）。差异来自 0 个回合、0 个场景中的不一致状态。

## 4. 描述性准确率（已观察状态，主口径）

| 子集 | 已观察 | P1 可评估 | 原始 MTU3D | 原始+P1[M0] | 原始+P1[采纳] | 无头分支接受次数 | idhead | idhead+P1[M0] | idhead+P1[采纳] | 规则 D 触发率 | 原预注册分支接受（对齐 / 原始） | 被接受 proposal 中未匹配 GT 点占比（中位数） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e7x | 13 | 13 | 46.2% | 46.2% | 46.2% | 2 | 53.8% | 46.2% | 46.2% | 38.5% | 5 / 8 | 26.5% |
| val36 | 26 | 26 | 80.8% | 76.9% | 69.2% | 3 | 80.8% | 73.1% | 76.9% | 53.8% | 5 / 12 | 33.0% |
| pooled | 39 | 39 | 69.2% | 66.7% | 61.5% | 5 | 71.8% | 64.1% | 66.7% | 48.7% | 10 / 20 | 26.5% |

## 5. 分类别（E7X，已观察且 P1 可评估）

| 类别 | 状态数 | idhead | idhead+P1 | 接受次数 |
|---|---|---|---|---|
| bed | 4 | 100.0% | 100.0% | 0 |
| chair | 1 | 100.0% | 100.0% | 0 |
| plant | 5 | 0.0% | 0.0% | 4 |
| toilet | 1 | 0.0% | 0.0% | 0 |
| tv_monitor | 2 | 100.0% | 50.0% | 1 |

## 6. 说明

- 估计量是按状态加权的配对差均值；CI 按场景重抽样；p 值来自场景层面的符号翻转。
- 所有排除都与结果无关；不再使用 1e-3 logit 过滤。
- 每个读出状态都通过了 A1–A9 状态一致性断言（见 R5 summary）。
- PTv3 编码器有非确定性；采纳记忆与 M0 的包相同时复用同一次编码。
