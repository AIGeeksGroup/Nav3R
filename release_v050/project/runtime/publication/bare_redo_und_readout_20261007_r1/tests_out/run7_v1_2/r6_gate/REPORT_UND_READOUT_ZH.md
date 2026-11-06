# 理解侧读出 v1.2（主终点：原始 MTU3D+P1 − 原始 MTU3D）结果报告

**状态**：`GATE_FAILED`（以下数字不是预注册终点结果）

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

验收门未通过，未计算终点。请先诊断。
