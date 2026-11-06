# 理解侧对齐读出（R4–R6）结果报告

**状态**：`DIAGNOSTIC_NOT_ENDPOINT`（以下数字不是预注册终点结果）

**警告**：components 状态为 `OLD_PLACEHOLDER_CODE_TEST_ONLY`，只用于检验代码路径，数值没有意义，不得引用。

- components：`/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_readout_20261007_r1/components_OLD_PLACEHOLDER.json`（sha256 `b81a513af0c60f18…`）
- 采纳的记忆策略：M5t09；θ_D = -54.21；θ_q = 0.8
- 统计：场景簇 bootstrap 10000 次（种子 20261007），场景符号翻转 200000 次（种子 20261008）

## 1. 验收门

| 门 | 结果 | 值 |
|---|---|---|
| components FINAL | **未通过** | OLD_PLACEHOLDER_CODE_TEST_ONLY |
| complete episodes >= 175/180 | **未通过** | 8 |
| R4 covers every complete episode | 通过 | 8/8 |
| M0 replay map sha 100 % (every decision of every R4 episode) | 通过 | 8/8 episodes |
| R5 state-match asserts A1-A9 on every slot state | 通过 | 0 |
| GT cloud quality: 0 degenerate clouds and GT-vs-label-v3 dominant-instance agreement >= 0.9 | 通过 | {'degenerate_states': 0, 'agreement': 0.9928027095681625, 'candidates': 2362, 'states_checked': 36, 'positive_target_share_median': 0.8923} |

## 2. 排除情况（只按技术原因）

| 子集 | 原因 | 回合数 |
|---|---|---|
| e7x | no_complete_record | 144 |
| val36 | included | 8 |
| val36 | no_complete_record | 28 |

## 3. 终点

| 终点 | 估计 [95% CI]，符号翻转 p | 状态 / 回合 / 场景 | 前者好 / 后者好 | 因排除去掉的状态 |
|---|---|---|---|---|
| 主终点：E7X，idhead+P1[采纳记忆] − idhead（对称单实例 > 50%） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 敏感性 1：旧的非对称口径（proposal 任意实例 ≥ 0.5，无支撑下限） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 敏感性 2：任意实例 ≥ 0.6（双方，支撑 ≥ 50） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 敏感性 3："已观察"只算 MTU3D 输入帧 | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 次要：180 回合合并（含 val-36） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 26 / 8 / 8 | 0 / 0 | - |
| 次要：采纳记忆 − M0（E7X） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 次要：采纳记忆 − M0（合并） | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 26 / 8 / 8 | 0 / 0 | - |
| 次要：idhead − 原始 MTU3D（E7X） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 次要：idhead − 原始 MTU3D（合并） | -7.69 pp [-25.00, +0.00]，p = 1.0000 | 26 / 8 / 8 | 0 / 2 | - |
| 次要：idhead+P1[M0] − idhead（E7X） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 次要（描述）：原始 MTU3D+P1 − 原始 MTU3D（已发表的 E7 规则，无规则 D） | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 描述（未预注册）：主终点只取决策序号 ≥ 4 | 无可用状态 | 0 / 0 / 0 | - / - | - |
| 描述：主对比只取 val-36 | +0.00 pp [+0.00, +0.00]，p = 1.0000 | 26 / 8 / 8 | 0 / 0 | - |

## 4. 描述性准确率（已观察状态，主口径）

| 子集 | 已观察 | P1 可评估 | 原始 MTU3D | idhead | idhead+P1[M0] | idhead+P1[采纳] | 规则 D 触发率 | 采纳记忆下 proposal 被接受（对齐 / 原始） | 被接受 proposal 中未匹配 GT 点占比（中位数） |
|---|---|---|---|---|---|---|---|---|---|
| e7x | 0 | 0 | - | - | - | - | - | 0 / 0 | - |
| val36 | 26 | 26 | 80.8% | 73.1% | 73.1% | 73.1% | 61.5% | 1 / 8 | 26.7% |
| pooled | 26 | 26 | 80.8% | 73.1% | 73.1% | 73.1% | 61.5% | 1 / 8 | 26.7% |

## 5. 分类别（E7X，已观察且 P1 可评估）

| 类别 | 状态数 | idhead | idhead+P1 | 接受次数 |
|---|---|---|---|---|

## 6. 说明

- 估计量是按状态加权的配对差均值；CI 按场景重抽样；p 值来自场景层面的符号翻转。
- 所有排除都与结果无关；不再使用 1e-3 logit 过滤。
- 每个读出状态都通过了 A1–A9 状态一致性断言（见 R5 summary）。
- PTv3 编码器有非确定性；采纳记忆与 M0 的包相同时复用同一次编码。
