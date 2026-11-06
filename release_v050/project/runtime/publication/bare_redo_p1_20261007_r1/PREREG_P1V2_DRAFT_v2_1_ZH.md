# P1/S1 v2_1 预注册草案（build-p1，2026-10-07；在 v2 草案上按独立审查 review-redo 的 RISK-2/3/4、MINOR-3 修订；草案，待负责人确认后加 sha 冻结，写于任何 v2 结果之前）

**相对 v2 草案的改动**：第 1 节第 1 项（错误一律致命）、第 9 项（规则 D 必选；bare 结果改用规则 C；覆盖排除要报告）、第 10 项（成功口径的来源），新增第 11 项（行数据防崩溃存储）。其余条款与 v2 草案逐字相同。

## 0. 范围与授权

- **授权**：用户于 2026-10-07 批准在修正后的协议上只用 train 重做（`PLAN_REDO_ZH.md` 第 2 节）。
- **数据**：
  - train600 的 bare 驱动采集 `bare_redo_train_capture_20261007_r1`；
  - GT 和标签 v2 来自 `bare_redo_gt_train_20261007_r1`；
  - S2 切分 `bare_v182b_scene_split_S2_20260919.json`（sha 85cab516…），training / selection / confirmation 为 101 / 20 / 24 个场景。
- **不使用任何 val 数据**：微调的 `--prepared-val36` 指向空目录，审计 m5。
- **方法改动声明**：本阶段**不改方法**，只把训练端改成与部署端一致（审计 m2），并改正选参流程（M2/F5、m5）。
  - 组件结构与部署相同：S1 backbone、pointsem 头、τ 0.5、minpts 30、前 16 个簇、verifier mlp_hand_ptv3、Platt 和 θ_q 门。
  - 插入规则与部署相同。

## 1. 固定不变的设计（事先确定，不看结果）

1. **点云**
   - S1 数据：对 inflow 做 M0（LRU 131072）replay。
   - verifier / Platt / θ_q 数据：用新 S1 做 M5t09 replay，策略定义取自 `mh_policy_patch.py`：protect、cap 131072、tau_keep 0.9、budget 16384。
   - 每个决策上，M0 的 sha 必须等于采集记录的值。**v2_1：任何不一致、replay 错误、预处理点数不一致、缺 GT、GT step 不一致、预处理 ValueError、不在 S2 切分里的场景，都是致命错误，整条流水线停止**（v2 是剔除该回合）。正式运行前，check 阶段必须在全部回合上 sha 全对。
   - replay 处理事务回滚。如果地图到达上限后发生回滚，按错误处理。
2. **预处理**：与部署 worker 逐项一致。
   - PTV3PreprocessConfig：grid 0.02，max_points 131072，min_points 128，min_conf 1e-5，percentile 5，12 m。
   - NAV3R_PTV3_OVERCAP=uniform，法向邻居 16。
   - 参考位姿取 worker 编码时用的位姿。
   - 断言预处理后的体素数等于采集时的在线 PTv3 点数。
3. **点级标签**
   - 取最近 GT 点，距离 ≤ 0.10 m。
   - 类别用官方 goals_by_category 的 6 个目标类，其余记为 other；没有匹配点记为 -1。
4. **S1 微调**
   - 使用 `s1_finetune_pointsem_v1.py` 的逐字节副本，sha 355a434a…，每次启动都核对。
   - 原参数：`--epochs 2 --eval-every 400`，lr 2e-5 / 3e-4，accum 4，bf16，seed 42，sel-limit 160。
   - 初始化复用 R2 v2 头（sha 0504e96c…）。
   - **只训 1 个 seed**，与原预注册和 PLAN 第 7 节一致。
   - checkpoint 只按 train S2 selection 的 goal mIoU 选，用 160 个随机 selection 点云，与原脚本相同。
5. **簇**：τ 0.5，minpts 30，0.10 m 体素 26 连通，按簇内平均 p 排序后取前 16 个，即部署的 max_proposals。
6. **verifier**
   - 只在前 16 个簇上训练。
   - 标签 purity30：簇内落在本回合目标实例上的点占比 ≥ 0.3。
   - 结构 mlp_hand_ptv3；特征是部署用的 22 维手工特征，加上按部署方式计算的 fp32 簇均值 PTv3 特征。
   - 训练函数 `train_mlp` 取自 r1_train_verifier_v1 的逐字节副本，训练和推理都用 fp32。
   - 3 个 seed（42 / 123 / 777）。每个 seed 取 selection AUROC 最好的 epoch，再在 seed 之间取 selection AUROC 最高者，与 v1 相同。
   - 手工特征的 mu / sd 只用 training 分区计算。
7. **Platt（P_raw）**
   - 拟合数据：training 分区里有点云的决策上的全部真实候选。
   - 标签：标签 v2 的 positives。
   - 拟合函数：r1_calibrate_proposals_v1 的 `logistic_fit`。
8. **θ_q：原预注册规则，原文引用**
   - `PREREG_P1_CLOSEDLOOP_ZH.md`："τ、minpts、θ_q：在 S2 selection 场景上按'回合级一阶反事实 net = rescued − broken'最大选取（并列取更高 θ_q），confirmation 只报告"
   - `PREREG_S1_P1D_ZH.md`："θ_q 由 selection 上严格代理 net 选定（并列取更高 θ）"
   - 网格取自代码 `r1_train_verifier_v1.THETAS`：{0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}。
   - **注意**：网格本身没有写在预注册文本里，这里补写固定下来。
   - **不再用 step A、half1 或任何其他结果覆盖。**
9. **反事实：按部署语义模拟**
   - 在固定的 bare 轨迹上，按决策顺序找第一次"有效触发"。
   - 一次触发需要同时满足：
     - 前 16 个簇里 verifier q 最大的那个 q ≥ θ；
     - q > P_raw(真实候选中最大的原始 logit)；
     - 决策 index ≥ 4（index ≤ 3 的插入不起作用，审计 F1）。
   - 结果判定：
     - **rescued**：bare 失败，且触发的簇满足 purity30；
     - **broken**：bare 成功，触发的簇不满足 purity30，且触发发生在倒数第二个决策或更早；
     - **覆盖**：规则 C 轨迹上的每个决策都有对应的行（没有点云的决策记为不可触发）。不满足覆盖而被排除的回合，按分区报告数量和 identity（v2_1，MINOR-3）。
   - **bare 轨迹与结果用规则 C（v2_1，RISK-4）**：
     - 每回合的 bare 结果读自 `bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json`（schema nav3r-redo-bare-outcomes-C/v1，由 export_outcomes_C_v1.py 生成），不再用记录里的 C0 字段 `success_010m`。
     - 该文件的 `confirm_rule.adopted` 必须等于组件实际采用的确认规则（`--expected-confirm-rule`）；被评估回合缺 identity 就报错。
     - 如果规则 C 让 bare 提前停（cf_step 非 null），C 轨迹上只存在记录 step ≤ cf_step 的决策。cf_step 那一步的决策发生在该步 STOP 动作之前，与 cf_confirm_eval_v2_x 一致。
     - 决策数 n 和 broken 条件 i < n − 1 都按截断后的决策列表计算。
   - **规则 D veto（v2_1：必选，RISK-3）**：部署时规则 D 触发则 P1 不出提议（`p1_proposals.propose` 提前返回），所以反事实必须带上规则 D。
     - 标志由 `p1_rule_d_flags_v2_1.py` 计算，与 build-m5 的 m5_ta_rows_v2 算法相同：用部署版 `f3_head_infer.Head`（sha 352eff5a…）；delta 只加在真实候选上；qfeat 用采集头缓存的 fp16 转 fp32（F4）；fused = logit + delta；真实候选里最大 fused ≥ θ_D 即触发。
     - 身份头和 θ_D 取 build-head 的最终结果，`dec_override_calibration_v2.json` 的 rule_choice.theta，并校验该 θ_D 是对同一个头 checkpoint 标定的（sha）。如果 rule_choice.theta 为 null，就显式记为规则 D 关闭，全部标志为 False，不能静默处理。
     - θ_q 必须带 `--rule-d` 运行。被评估回合中任何一个决策缺标志都报错，不得当作 False。
     - 不带规则 D 的结果只作敏感性分析：输出里 theta_q 为 null，不能被选用。
   - v1 语义（不加 P_raw 条件，也不加 index 条件）的结果只作对照。
10. **bare 成功的口径**（取自 bare_outcomes_C.json：`success_010m`，或 `stop025` 即 StopSR@0.25）：主口径 `success_010m`，即标准 SR@0.10，与 PLAN 决定 2 的建议一致。如负责人改为 0.25 m，全文替换。另一口径只报告。

11. **行数据存储（v2_1，RISK-2）**
    - 每个回合先写进 `episodes/.tmp_<id>/`，`done.json` 最后写入，然后用一次原子 rename 发布。每一行带 run_id。
    - 断点续跑时删除本 shard 残留的 .tmp_，并从头重算该回合。
    - 下游只通过 `p1v2_1_rows.load_rows` 读取，它会拒绝以下情况：run_id 与 done.json 不一致；cfeat 不是 0..n−1；行数与 done.json 不符；目录里存在旧 v2 的 shard 文件。
    - Platt 的对齐问题全部致命：positive 不是真实候选、训练分区的点云决策没有标签行、标签 step 与记录不一致。

## 2. S1 启动门（替代 val-36 门，审计 m5）

在 **train confirmation 分区的全部 v2 点云**上计算逐点 goal mIoU（6 个目标类的平均 IoU），比较三方：

- 新 S1；
- 旧 S1（s1_ft_e2）；
- R2-init（冻结 Sonata 加 R2 v2 头）。

**提议的门**：用部署精度，即 fp32 编码、fp16 缓存、Morton 重排后的结果。同时满足以下两条才算通过：

- 新 S1 ≥ 旧 S1；
- 新 S1 ≥ R2-init。

训练精度（bf16）的数值和逐类 IoU 一并报告。

- **通过**：用新 S1 进入 M5t09 rows → verifier → Platt → θ_q。
- **未通过**：链路停下，报告给负责人。不自动回退到旧 S1，也不做第二次训练。

## 3. 报告内容（不参与选择）

- **confirmation 分区**：verifier AUROC、选定 θ_q 下的 rescued / broken / net、两种成功口径、v1 语义网格。
- **全流程计数**：剔除的回合数（sha 不一致、回滚）和回滚次数。

## 4. 需负责人确认的事项

1. 门的定义：用部署精度还是训练精度？用"≥ 旧 S1 且 ≥ R2-init"，还是只要求"≥ R2-init"？
2. 成功口径：0.10 m 还是 0.25 m？
3. 规则 D：v2_1 改为必选。如果 build-head 无法标定 θ_D（rule_choice.theta 为 null），是否接受"显式关闭规则 D"的版本？
7. 规则 C 的 cf_step 截断语义（step ≤ cf_step）需要 confirm-select 的负责人确认（UNVERIFIED）。
4. 训练路径是 bf16 且没有 RNG fork，部署是 fp32。按指示未改 S1 脚本。是否接受"selection 用训练精度、门用部署精度"这种安排？
5. θ_q 的 selection 只有约 20 个场景（v1 覆盖 86 个回合）。打平很常见，打平时取更高 θ 会偏保守。是否维持原规则？
6. GT v2 的深度窗口 (0.03, 12) m，以及 positives 用原始计数还是体素去重计数。这两项由 build-gt 和负责人决定，本流水线照单使用。
