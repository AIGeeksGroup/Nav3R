# 理解侧读出 R4–R6（build-readout，2026-10-07）

**状态**：
- 代码已构建，并在 R1 冒烟运行上用旧组件（`components_OLD_PLACEHOLDER.json`）做了代码路径测试。测试结果没有意义。
- **没有做任何正式运行。**
- 预注册草案见 `PREREG_UND_READOUT_DRAFT_ZH.md`，待 lead 审定。

**依据**：
- `reports/redo_20261007/recipes/recipe_und.md`，R4–R6
- `PLAN_REDO_ZH.md` 第 4 节
- 审计 `findings_understanding.md`，F1–F7

## 文件

| 文件 | 作用 |
|---|---|
| `und_readout_common.py` | 公共模块：components 加载与 sha 复核、MapState、严格的已提交 inflow 回放、路线索引（自动识别 `gt_clouds*` 和 `semantic_evaluation*` 目录）、纯度口径、R4 行读取 |
| `r4_proposal_replay_v1.py` | R4：对 M0 和采纳策略做 proposal replay，生成 GT 直方图，并做 GT 质量检查（GPU 5） |
| `r5_aligned_readout_v1.py` | R5：对齐读出，含 A1–A9 状态一致性断言（GPU 5 或 CPU） |
| `r6_stats_v1.py` | R6：验收门、排除表、终点、场景簇 bootstrap 和符号翻转检验，并生成中文报告（CPU） |
| `components_TEMPLATE.json` | 新组件模板，所有 `<FILL>` 项必须填写，状态为 FINAL |
| `components_OLD_PLACEHOLDER.json` | 当前部署的旧组件，**只供测试** |
| `run_readout_v1.sh` | 生产链，用 `STAGE=r4\|r5\|r6` 选阶段（未启动） |
| `tests/` | `test_cpu_v1.py`（T1–T8）、`test_r5_negctl_v1.py`（断言负对照）、`compare_r4_reruns_v1.py`、`run_smoke_tests_v1.sh` |
| `tests_out/run*/` | 测试输出 |
| `dev/dev_gtalign.py` | 诊断脚本：检查 GT 点云与地图、支撑点的对齐，以及语义 id |

## 关键设计

- **inflow 回放（R4）**
  - inflow 只含已提交的合并，因此回放严格核对步号，**不用** `p1v2_common` 的回滚启发式。理由：在只含已提交合并的 inflow 上，这个启发式只会在数据损坏时触发，而且会把错误掩盖掉，测试 T3 演示了这一点。
  - 对于被回滚的合并：M0 一律跳过；采纳策略只在其包与 M0 逐位相同时跳过，否则该策略在本回合判为无效，属于技术排除。
  - MapState 逐字复制自 `mh_replay_v3`，支持全部 12 种策略，以便 M5 重选采纳任何一种。
- **q 值来源**：P1 的 q 来自部署的 `PointProposer.propose`，簇成员用逐字复制的部署聚簇代码重算，并断言两者一致。
- **GT 质量**：
  - 每个 proposal 保存完整的 GT 实例直方图，之后任何纯度口径都能重算。
  - 只有 1 种实例 id 的 GT 点云判为退化。
  - 在同一状态上，用 MTU3D 候选的支撑点检查：GT 点云给出的主导实例应与标签 v3 的主导实例一致。这一项是 R6 的门。
- **对齐读出（R5）**：
  - 决策逻辑沿用 `e7_aligned_v2.py`（sha `6d427908…`）。
  - 头的 query 特征取 fp16 qfeat，再做 `.half().float()`（F4）。
  - A1–A9 要求精确相等，任何一条失败即中止。

## 测试（GPU 5，峰值 1.9 GiB，每轮约 1.5 分钟）

每轮的日志在 `tests_out/<轮次>/smoke_tests.log`。

**`tests_out/run4_v1_1`**：v1_1 冒烟，GT v2_1 正常。

| 测试 | 结果 |
|---|---|
| CPU T1–T8 | 全部通过 |
| R4 | M0 sha 2/2，高分辨率点数 2/2；GT 与标签 v3_1 主导实例一致 159/159 |
| R5 | A1–A9 2/2 |
| 负对照 | 22 个篡改全部被检出 |
| R6 | 门未通过时正确返回 GATE_FAILED（components 非 FINAL、1/180 回合）；diagnostic 模式跑通；GT 质量门通过 |

**`tests_out/run4_old`**：旧冒烟，GT v2 全为 id 0。R4 判为退化，R5 将其排除出 P1 对比，R6 的 GT 质量门不通过（一致率 0.013）。

## 运行（留给 lead）

```bash
cd $K
cp components_TEMPLATE.json components.json    # 填写全部 <FILL>，status 设为 FINAL
STAGE=r4 NSH=4 bash run_readout_v1.sh           # GT_SUBDIR=... 可显式指定 GT 目录
STAGE=r5 bash run_readout_v1.sh
STAGE=r6 bash run_readout_v1.sh
```

所有脚本都拒绝覆盖已有输出，只写本包目录。
