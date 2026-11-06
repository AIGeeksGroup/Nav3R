# 理解侧对齐读出（R4–R6）结果报告

**状态**：`GATE_FAILED`（以下数字不是预注册终点结果）

**警告**：components 状态为 `OLD_PLACEHOLDER_CODE_TEST_ONLY`，只用于检验代码路径，数值没有意义，不得引用。

- components：`/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_readout_20261007_r1/components_OLD_PLACEHOLDER.json`（sha256 `b81a513af0c60f18…`）
- 采纳的记忆策略：M5t09；θ_D = -54.21；θ_q = 0.8
- 统计：场景簇 bootstrap 10000 次（种子 20261007），场景符号翻转 200000 次（种子 20261008）

## 1. 验收门

| 门 | 结果 | 值 |
|---|---|---|
| components FINAL | **未通过** | OLD_PLACEHOLDER_CODE_TEST_ONLY |
| complete episodes >= 175/180 | **未通过** | 1 |
| R4 covers every complete episode | 通过 | 1/1 |
| M0 replay map sha 100 % (every decision of every R4 episode) | 通过 | 1/1 episodes |
| R5 state-match asserts A1-A9 on every slot state | 通过 | 0 |
| GT cloud quality: 0 degenerate clouds and GT-vs-label-v3 dominant-instance agreement >= 0.9 | **未通过** | {'degenerate_states': 2, 'agreement': 0.012578616352201259, 'candidates': 159, 'states_checked': 2, 'positive_target_share_median': 0.0} |

## 2. 排除情况（只按技术原因）

| 子集 | 原因 | 回合数 |
|---|---|---|
| e7x | no_complete_record | 144 |
| val36 | gt:gt_degenerate | 1 |
| val36 | no_complete_record | 35 |

验收门未通过，未计算终点。请先诊断。
