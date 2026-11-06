# 预注册补遗定稿：以"E1 + P1 对 E1"为主要导航对比（负责人，2026-10-08 约 05:00 UTC，写于 e1p1 正式运行之前）

下文草案逐字生效，另有以下补充与更正。

1. **主闭环全部恢复（用户 2026-10-08 决定）**
   - 主闭环 `bare_redo_closedloop_20261007_r1` 的三个 arm（E1、head_q_dec、p3mh）都续跑到各 1000 个回合，与本包的 e1p1 同时运行。
   - 主闭环原预注册的主对比（p3mh − head_q_dec、head_q_dec − E1）按其原预注册完整报告，在报告中称为"原预注册主对比"，紧接在本补遗的主对比之后，并列报告。
   - 草案"局限"一节中"head_q_dec / p3mh 已暂停、回合数不足"的说法因此不再成立。

2. **披露（必须写进论文和报告）**
   - 把主要对比改为"E1 + P1 对 E1"，是用户在 2026-10-08 决定的。决定之前，已经看过以下 val 结果：
     - 主闭环的中期结果（558 个共同回合）；
     - 理解侧原预注册读出（`runs/r6_v1_1`）。
   - 因此，这个主对比**不是**在看到 val 结果之前预注册的。
   - 本对比的所有组件和阈值（θ_q 0.6、persist 2）都只在 train 上选定，见 `PREREG_P1_E1P1_SELECT_ZH.md`（sha 32a187ae…），选定之后没有根据任何 val 结果调整。
   - 同一天，理解侧也按同一论点改了主终点（原始 MTU3D + P1 − 原始 MTU3D），已读出：−3.93 pp [−6.07, −2.05]。按预注册规则，该结果照实报告。
   - 本导航主对比的结论只依据其自身 CI，不因理解侧结果作任何调整。

3. **主对比的判定**
   - 只有一个主对比：e1p1 − E1（标准 SR@0.10）。
   - 正结果的标准：按场景聚类的 95% CI 下界 > 0。
   - 次要指标和背景结果只作描述。

各文件的 sha 见 `sha256_prereg_e1p1_final.txt`。

---

# 预注册补遗草案：以"E1 + P1 对 E1"为主要导航对比（2026-10-08，草案）

**状态：草案。** 负责人确认后，原样复制为 `PREREG_E1P1_ADDENDUM_ZH.md`（定稿），再运行 `setup --replace` 把它的 sha 固定下来。定稿 sha 没有固定之前，调度器拒绝启动正式运行。

## 授权与背景

- 用户 2026-10-08 决定：论文的**主要**导航对比改为"E1 + P1"对"E1"。
  - E1 + P1 = 裸 MTU3D + C0 + BFIX a+b + 把 P1 点云提案插入 MTU3D。
  - **不用**身份头，**不用**规则 D，**不用** M1/M2 stop flags。
- 主闭环 `bare_redo_closedloop_20261007_r1` 已按用户要求以 STOP_REQUEST 暂停：
  - 已有 E1 592、head_q_dec 592、p3mh 580 条记录；
  - 它的 E1 arm 由负责人另行续跑到 1000 条，作为本对比的配对对照组。
  - 本包对主闭环只读。

## arm e1p1（本包）

**组件**：全部来自 `components_e1p1.json`（PRODUCTION），由 `components_e1p1_v1.py` 加载和校验。

| 组件 | 取值 | 来源 |
|---|---|---|
| 确认规则 | C0 | 必须等于主闭环 `components.json` 中的规则（sha 固定），保证与主闭环 E1 严格配对 |
| BFIX | a+b | — |
| stop flags | 无 | 断言为空 |
| S1 backbone、pointsem、verifier、calibration | 与主闭环 p3mh 相同（build-p1 v2_1） | — |
| Platt a / b | 与 calibration json 逐值相等 | — |
| θ_q | **0.6** | `theta_q_e1p1.json`（sha `e0cfa977…`） |
| persist | **2** | 同上，是同一网格格子（0.6, 2）的联合选择，按 `PREREG_P1_E1P1_SELECT_ZH.md` |
| persist 半径 | 1.0 m | — |
| τ / minpts / 前 k 个簇 | 0.5 / 30 / 16 | — |
| 记忆策略 | M5t09 | M5 采纳结果 `mh_eval_v2_3.json` 的 `adopted_memory_policy` |
| 点云预处理 | 部署配置 | — |

`theta_q_e1p1.json` 的 provenance 还要核对：
- verifier 和 calibration 的 sha 与 components 中的一致；
- Platt 一致，`p1_proposals.py` 的 sha 一致；
- 选参时规则为 C0、rule D 关闭、前 16、persist 半径 1.0。

**worker**：`e1p1_worker_entry_v1.py`，由 p3mh 的 worker 去掉身份头得到。
- MTU3D 的 ground、og3d、Decision logits 原样使用，并逐决策断言它们与 native 完全一致。
- P1 用 `PointProposer` 选提案，`rule_d_fired` 恒为 False。
- 获胜提案用 `insert_winner` 插入，方式与 p3mh 相同；`gate_ground_logits` 是冻结 logits 在插入位置加 100。
  - runner 只在 M1/M2 门里读这个值，而 E1 没有 M1/M2。
- persist = 2 的含义：只有当提案在相邻两个决策上都合格（q ≥ θ_q、q > P_raw，且两次的中心相距 ≤ 1 m）时才插入；第一个合格的决策记为 `persistence_pending`。
- M5t09 的保护集更新与 p3mh 相同。

**协议**：与主闭环完全相同。
- runner 入口逐字节相同（sha `5ab0be69…`），代码根相同；
- 回合同为 `selection1000.json`，排队方式同为每 4 个回合一块、ORDER_SEED 20261007；
- navmesh 重新烘焙，深度和每次决策前的扫描与主闭环一致；
- 500 步上限，成功距离 0.10 m。

## 分析（预先固定）

脚本：`redo_closedloop_compare_e1p1_v1.py`。

1. **主要对比**：e1p1 − E1，标准 SR@0.10（STOP 且到视点的最终 DTG < 0.10 m），在 1000 个配对回合上计算。E1 取自主闭环的 `runs/E1_chunk*`。
   - 场景聚类配对 bootstrap，10,000 次，seed 20261007，95% 百分位 CI；
   - 场景符号翻转检验，200,000 次，双侧。
   - 只有这一个主要对比，因此不需要多重比较校正。
2. **次要指标**：同一对比在 StopSR@0.25、SPL、MTU3D SR 上的结果。
3. **背景，只作描述**：
   - 主闭环中 head_q_dec 与 p3mh 在已有回合上的结果，分别与 E1、e1p1 配对；
   - e1p1 的 P1 统计：插入次数、`persistence_pending` 次数。
4. **half0 / half1**：只为连续性报告，不是选择集。
5. **按类别**：只作描述。

## 有效性检查

由 `redo_closedloop_validate_e1p1_v1.py --main-e1` 执行。

- **e1p1**：
  - 1000 条记录，没有重复；
  - depthspin 的全部检查；
  - 溯源表等于配置；
  - C0 计数和 clause 用 runner 中原样截取的函数重算；
  - BFIX-a / BFIX-b 检查，其中 near 独立重算；
  - stop 规则为 waypoint；
  - 没有任何头审计；
  - P1 常数等于组件；
  - gate logits 与插入位置一致；
  - persist 的连击计数独立重算，并与 `persistence_pending` 和插入逐一对应；
  - worker 不变量成立，不出现视频或缓存。
- **E1 对照组**：用主闭环自己的校验器和配置，在只读方式下校验 1000 条 E1 记录。

## 资源与存储

- GPU 只用 4/6/7，cap 为 10/0/10/10；job_mib e1p1 为 11800。
- **与主闭环共享显存记账**：两个包的进程都算本方；主闭环在跑的 shard 按它自己的 job_mib 计入。
- **成本估计**：约 135 job-h，参照 depthspin 重跑 p3mh 的每回合 487 s；去掉头之后应相近或略少，**UNVERIFIED**。
- **存储**：只写记录和审计，约 1.5 GB。

## 局限

- θ_q 和 persist 是在 bare 驱动的 train 轨迹上用一阶反事实选出的。
- PTv3 编码器不确定，因此 e1p1 无法逐位复现。
- 主闭环的 head_q_dec / p3mh 已暂停，回合数不足，只作背景参考。
