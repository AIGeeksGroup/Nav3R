# 预注册草案 v2_3：点记忆策略（M5t09 家族）只用 train 的重新选择（build-m5，2026-10-07）

**版本**：v2_3，取代 v2、v2_1、v2_2（原文件保留不改）。
- v2_3 落实负责人 2026-10-07 的决定 D10：OSG 也在 cf_step 处截断。评估脚本为 `mh_eval_v2_3.py`，生产链为 `run_m5select_v2_3.sh`。
- v2_1 落实负责人 2026-10-07 对待定事项的决定（D7–D8、第 6 节）。
- v2_2 落实独立审查：RISK-4（D9）、NOTE-1、NOTE-3（第 6 节已知局限）。
- v2_2 的评估脚本为 `mh_eval_v2_2.py`；组件填写沿用 `m5_fill_components_v2_2.py`。

**状态**：草案，待负责人确认后记录 sha 冻结。写于任何新组件训练完成之前，也写于任何 v2 replay 结果之前（包内只有测试结果，测试用的是旧组件和合成标签，数值没有意义）。

**包**：`publication/bare_redo_m5select_20261007_r1/`

## 0. 授权与依据

- 用户 2026-10-07 的决定（见 `bare_redo_train_capture_20261007_r1/PREREG_REDO_CAPTURE_ZH.md` 授权一节）：
  - "选参指标用标准 SR@0.10"
  - "M5 只用 train TA 门决定是否采纳"
- 总方案：`reports/redo_20261007/PLAN_REDO_ZH.md` 第 2 节 M5t09 行；配方：`recipes/recipe_select.md` A 节。
- 原预注册：`bare_memhorizon_20261001_r1/PREREG_MEMHORIZON_ZH.md`，sha256 `6cc71413…aec2f5`。原评估代码：`mh_eval_v1.py`，sha256 `d7a77742…34efda7`。
- 不使用任何 val 数据；val 闭环只作报告用的测试。

## 1. 不变的部分（原预注册原文引用）

**记忆策略网格**（原文表格，逐字不变；代码中由 `mh_policy_patch.POLICY_SPECS` 提供，并断言等于该表和 `mh_replay_v3.POLICIES`）：

> | 代号 | 策略 | 参数网格（预先固定） |
> |---|---|---|
> | M0 | 部署：LRU，131,072（对照） | — |
> | M1a / M1b | LRU，扩容 | 上限 262,144 / 524,288；PTv3 上限取同值，不额外抽稀 |
> | M2a / M2b | 空间就近保留：超限时先淘汰离当前相机水平距离最远的体素，同距离先淘汰更旧的 | 上限 131,072 / 262,144 |
> | M3 | 新近度与距离混合：淘汰分数 s = age(步) + κ·d_xz(m)，分数高者先淘汰 | κ ∈ {2, 5, 10}，上限 131,072 |
> | M4 | 两层：细层同 M0；被淘汰的点进入 0.06 m 粗层（每体素保留置信度最高的点，LRU，上限 131,072）；决策时 PTv3 输入为细层点，加上细层未覆盖的粗体素点 | — |
> | M5 | 目标感知保护：决策时 p_goal > τ_keep 的点，其所在地图体素免于淘汰；预算 16,384 个体素，超出先放出最旧的；保护点留在地图中，每次决策重新编码；若重新编码后 p < 0.5 则解除保护 | τ_keep ∈ {0.7, 0.9}，上限 131,072 |
> | M6 | 积分距离限制：只写入离相机 ≤ 3.5 m 的点 | 上限 131,072 |

> **可行性约束**（闭环成本）：PTv3 输入均值 ≤ 262,144 点；每步合并时间均值 ≤ 对照的 3 倍。

**指标**（原文）：

> 1. **主指标**：TA 对齐 OSG。与 `ta_eval_v2` 相同，即身份头、规则 D、P1，判对标准为纯度 ≥ 0.5，只计已观测的状态。
> 2. **召回**：已观测状态中目标在 PTv3 输入里（≥ 50 点）的比例；存在正确提议的比例。
> 3. **导航代理**：带门控（规则 D 与 Platt），结果标签为纯度 ≥ 0.3；只用完整覆盖的回合。
> 4. 运行开销。

**选择与门槛**（原文）：

> **选择**（只用 TA selection）
> - 前提：带门控的 selection 导航代理不低于 M0，且满足可行性约束。
> - 在此前提下取 selection 对齐 OSG 最高的策略；并列取参数更少者。
>
> **报告**：在 TA confirmation 上比较所选策略与 M0，使用场景簇配对 bootstrap。
>
> **闭环门槛**（half1 开发半区）
> - TA confirmation 上，对齐 OSG 比 M0 高至少 1 pp；
> - 带门控的 confirmation 导航代理不低于 M0 减 3。
>
> 若首选未过门槛，按 selection 排名依次检验下一名，最多 3 个，事先声明。

> **不做**：不写类别专用规则；不在 val 上调参。

**实现细节同 `mh_eval_v1.py`，逐项保留**：
- "并列取参数更少者"用原代码的简单度顺序 `M0, M6, M1a, M2a, M1b, M2b, M3k2, M3k5, M3k10, M4, M5t07, M5t09`。
- "+1 pp"比较的是点估计，不是 CI 下界。
- bootstrap：按场景簇配对，10,000 次，seed 20261001。
- 已观测状态：标签行 `observed_so_far`。
- 身份判对：头的 fused argmax 落在 `positives` 中。
- 提议采纳：最佳 q 的提议需同时满足 q ≥ θ_q、q > Platt(最大原始 logit)、规则 D 未触发。
- 导航代理：沿 bare 轨迹找第一个通过的决策（v2_1：决策 index < 4 的不算，见 D7）。
  - rescued：bare 失败且该提议纯度 ≥ 0.3；
  - broken：bare 成功、提议纯度 < 0.3，且不是最后一个决策。
  - 回合内每个决策都要在每个策略下有非错误的 replay 行，并且已对齐。

## 2. 已决定的改动

| # | 改动 | 依据 |
|---|---|---|
| D1 | **数据**：inflow、头缓存、记录全部来自协议修正后的 train600 采集 `bare_redo_train_capture_20261007_r1`，只用 `cap_train_chunk*` 中完整记录所在的目录；同一 identity 出现两条完整记录时直接报错。TA 回合不变：`panel_identities_ta.json`（sha `2ec40a3c…`，184 个回合，selection 86 / confirmation 98）。**已核对：184/184 都在 `selection_train600.json` 中。** | PLAN §2、recipe A |
| D2 | **inflow 回滚修复**：本次采集的 recorder 不会删掉 worker 事后回滚的 merge（约 7% 的回合首个 merge 被回滚），旧 `mh_replay_v3` 会重放错误。改为导入 build-p1 的 `p1v2_common.MapState`（sha `7776b4a0…`，带事务回滚，不复制修改）。其余 4 种 kind 调用 `mh_replay_v3.MapState` 的原方法。逐决策核对 M0 sha。 | 任务说明、build-p1 470/470 |
| D3 | **新组件**：身份头（中位 seed）、θ_D、S1 backbone 和 pointsem 头、verifier、Platt、θ_q 全部取自 `components_NEW.json`。该文件由 `m5_fill_components_v1.py` 从 build-head、build-p1 的产物生成，所有文件都 sha 固定，并核对 θ_D、θ_q 与其来源文件一致。 | PLAN §2 |
| D4 | **GT v2 和标签 v2**：来自 `bare_redo_gt_train_20261007_r1`，主字段为 `positives`（v1 口径）。 | build-gt |
| D5 | **导航代理的 bare 成功口径**：改为记录中的 `success_010m`，即标准 SR@0.10。v1 用的是 StopSR@0.25（`stop_called` 且 final_dtg ≤ 0.25）。`success_025m` 只报告。v2_2 起由 D9 细化：结果取自阶段 C 的结果文件，不再取采集记录。 | 用户决定 |
| D6 | **采纳门**：selection 排名前 3 中，第一个通过 TA confirmation 门的策略即被采纳（门的定义同第 1 节）。都不通过时保留 M0，即不打记忆策略补丁，用部署的 LRU 131,072。val 闭环只作报告用的测试，不参与采纳。原 half1/half0 闭环门与附录一、二不再适用。 | 用户决定 |
| D7 | **导航代理门改用审计 F1（部署）语义**：在 bare 轨迹上找第一次有效插入时，决策 index < 4 的插入跳过。原因是 MTU3D 的 min_decision_num 使这些插入在闭环中不起作用，v1 的代理会把它们算作 rescued/broken。这是保真度修复，与 build-p1 θ_q 反事实的语义一致。selection 前提"带门控代理 ≥ M0"和 confirmation 门"≥ M0 − 3"都用 F1 语义计算；ungated、纯度 0.5、另一成功口径三个报告变体同样用 F1 语义；v1 语义只报告（`nav_gated_v1`）。其余定义不变。 | 负责人决定 2026-10-07（审计 F1） |
| D8 | **TA 回合不全时不放行**：生产评估不接受 `--allow-missing-ta`（`mh_eval_v2_1.py` 对 selection 组件直接拒绝）。若有 TA 回合无法采集，由负责人另行决定。 | 负责人决定 2026-10-07 |
| D9 | **导航代理的 bare 结果改取阶段 C 的结果**（审查 RISK-4）：记录中的 `success_010m` 是 C0 规则下的结果，若阶段 C 采纳了别的确认规则，结果和停止步都可能不同。细则见表后。 | 审查 RISK-4，负责人 2026-10-07 |
| D10 | **OSG 也在 cf_step 处截断**：采纳规则下，bare 轨迹在反事实 STOP 处结束，之后的状态在部署轨迹中不存在。因此 OSG（以及召回、开销等逐决策指标）只用记录 step ≤ cf_step 的 TA 状态，对所有策略一致剔除，计入对齐丢弃 `after_cf_stop (D10)` 并报告数量。采纳 C0 时 cf_step 全为空，不影响。 | 负责人决定 2026-10-07 |

**D9 细则**：
- 结果改读 `bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json`（schema `nav3r-redo-bare-outcomes-C/v1`），sha 固定在 `components.bare_outcomes`。
- `components.confirm_rule.adopted` 取自 `confirm_select.json` 的 `choice.adopted`，sha 固定；结果文件中的 confirm_rule 和 `confirm_select_sha256` 必须与之一致。
- 结果文件必须覆盖 train600 的全部 600 个 identity，缺一个就报错。
- 字段对应：`success_010m` → `success_010m`，`success_025m` → `stop025`。
- 若 `cf_step` 非空（新规则让回合提前 STOP），导航代理只扫描记录 step ≤ cf_step 的决策，"broken 需不是最后一个决策"按截断后的序列计算。（v2_2 中逐决策的 OSG 仍用全部采集状态；v2_3 起由 D10 取代。）
- 采纳 C0 时，每个 TA 回合的结果必须与采集记录一致（`cf_step` 为空且 `success_010m` 相同），否则报错。

## 3. 实现层面的变化（规则不变，逐条说明）

1. **TA 行与 inflow 来自同一次采集**：
   - 头缓存在每个决策都会写出，TA 行由 `m5_ta_rows_v2.py` 用新头计算，算法与部署的 `F3Head.apply` 相同。测试中 19/19 逐位相等，规则 D 标志也一致。
   - 仍执行 v1 的对齐丢弃规则（真实候选数相同，原始 logit 差 ≤ 1e-3），并报告丢弃数。同一采集下预期为 0，测试中头缓存与 inflow 19/19 逐位相同。
2. **新增的对齐检查**（不满足即丢弃，并计数）：
   - 标签行的候选数和候选序号等于头缓存中的真实候选；
   - 标签 `step` 等于记录 `step`；
   - GT 文件的 `step` 等于记录 `step`，不一致直接报错。
3. **M0 自检扩展**：每个决策核对 sha、step、count，并核对 M0 的 PTv3 输入点数等于在线的 `highres_point_count`。任一项失败，整个回合剔除并计数。回滚发生时地图已满、或步号无法解释，也整回合剔除。
4. **相同输入只编码一次**：同一决策上，若两个策略的地图和预处理结果完全相同（按全部数组的 sha 判断），就共用一次 PTv3 编码和 P1 结果，保护集仍各自更新。
   - 好处：消除 PTv3 自身非确定性在"实际相同"的策略之间造成的假差异，并节省时间。
   - 测试：关闭后地图和点数逐一相同，提议数相同，q 最大差 0.008（PTv3 非确定性），纯度完全相同。
5. **P1 一致性检查**：每个进程的前 5 个有提议的决策，簇和 q 必须与部署的 `PointProposer.propose` 完全一致（atol 1e-6），否则报错停止。v1 只检查前 3 个。
6. **硬编码常量改为参数**：v1 中的 `U / S / L / AN / THETA / THETA_D` 都改由 `components.json` 提供，包括 build-gt 指出的 `L`。
7. **报告新增变体**（不参与选择和门）：
   - 导航代理的 v1 语义（`nav_gated_v1`，不跳过 index < 4）；
   - 另一成功口径；
   - 纯度 0.5 的代理。

## 4. 排除规则（全部计数报告）

- 回合层面：
  - M0 自检失败；
  - 回滚无法解释，或回滚时地图已满；
  - inflow 元数据与记录不符；
  - GT 文件缺失或步号对不上。
- 决策层面：
  - 没有 inflow，即在线时没有点缓存；
  - 头缓存与 inflow 未对齐；
  - 缺标签行，或标签候选、步号不符；
  - 任一策略在该决策上出错（例如点数 < 128 导致 prepare 报错）。出错的决策退出 common 集合，与 v1 相同。
- 导航代理：回合内有任何决策不在所有策略的有效行中，该回合不计入。
- **TA 回合不全时**：只要 184 个回合中有任何一个没有完整记录，eval 拒绝运行；生产中不允许 `--allow-missing-ta`（D8），由负责人决定。

## 5. 输出

`runs/mh_eval_v2_3.json` 中包括：
- 各策略各分区的指标；
- 可行性、eligible、排名、门的结果；
- `adopted`；
- `adopted_memory_policy`：即闭环 worker 读取的格式，`arm["memory_policy"] = dict(mh_policy_patch.POLICY_SPECS[pol], name=pol)`。
  - 例：部署包 `bare_depthspin_rerun_20261006_r1/package_config.json` 的 `arms.p3mh_M5t09.memory_policy = {"kind": "protect", "cap": 131072, "tau_keep": 0.9, "budget": 16384, "name": "M5t09"}`；
  - 配套 `mh_policy_patch_sha256 = 61a0593d…`。
- `closed_loop_arm_fragment`：闭环 arm 中由本选择确定的字段，包括 `memory_policy`、`head_checkpoint`、`head_inputs`、`head_hidden`、`decision_override_theta`，以及 `p1{pointsem_checkpoint, verifier_checkpoint, calibration_json, tau, minpts, theta_q, max_proposals, backbone_state}`，另附各组件的 sha；
- 不采纳时 `memory_policy = null`，即闭环用不带 mh 补丁的 P3 arm；
- 全部丢弃计数、回滚统计、M6 发散下界、编码复用数、P1 检查数和 provenance；
- 所用确认规则、结果文件的 sha，以及截断统计（被截断的回合数、cf 停止后的决策数、结果与记录不同的回合数）。

## 6. 负责人决定（2026-10-07，已落实）

1. **导航代理门**：用审计 F1（部署）语义，v1 语义只报告（D7）。
2. **标签口径**：用 `positives`（v1 原始计数）。
3. **纯度规则**：M5 选择保留 v1 的"目标实例点占比 ≥ 0.5"，选择规则不变；对称的"单实例占比 > 50%"只用于理解侧终点。
4. **M6 的反事实近似**：照录制的接受与拒绝序列重放，与 v1 相同；另报告"过滤后地图 < 128 点仍被接受"的 merge 数，作为发散下界。
5. **TA 回合不全**：不放行（D8）。
6. **相同输入只编码一次**：保留开启。
7. **规则 D 关闭**：θ_D 规则选不出值时，`m5_fill_components_v1.py` 继续拒绝；`--allow-rule-d-off` 需要用户批准，`run_m5select_v2_1.sh` 不透传该参数。

**已知局限**（只报告）：
- S2 selection 场景被重复使用：θ_D、θ_q、verifier 的 epoch 选择，以及本选择，都用它；
- v1 中导航代理门很弱：74 个回合里 70 个持平；
- PTv3 编码器有非确定性；
- 查询特征 qfeat：缓存中是 fp16，与训练端一致；闭环现已应用审计 F4（推理时 `.half().float()`），因此由 fp16 缓存计算的 TA 行与部署完全一致（审查 NOTE-1，更正 v2/v2_1 的说法）。
- **对 M5 类策略有利**（审查 NOTE-3）：verifier、Platt 与 θ_q 都在同一 S2 selection（以及 training）场景上、用 M5t09 replay 的行训练或选出。因此在 TA 上比较各记忆策略时，M5t09 以及 protect 类策略（M5t07）的提议分布与 P1 组件的训练分布最接近，比较偏向它们。这一偏差无法在本设计内消除，只报告；M0 对照与其他策略承受的是分布偏移。
