# P1/S1 v2_1 预注册定稿（负责人确认，2026-10-07 约 15:00 UTC；写于 GT 全量完成和任何 P1 结果之前）

本文件定稿 `PREREG_P1V2_DRAFT_v2_1_ZH.md`（sha 见 `sha256_prereg_p1v2_final.txt`）。草案第 1–3、11 节**逐字生效**，第 4 节的待确认事项按下表处理。

| # | 事项 | 决定 |
|---|---|---|
| 1 | S1 启动门 | 用**部署精度**（fp32 编码 → fp16 缓存 → Morton 重排），在 train confirmation 分区的全部 v2 点云上算逐点 goal mIoU。必须同时满足：新 S1 **≥ 旧 S1（s1_ft_e2）** 且 **≥ R2-init**。训练精度的数值只报告。不通过就停链报告：不回退，也不重训。 |
| 2 | bare 成功口径 | `success_010m`（标准 SR@0.10），取自 `bare_outcomes_C.json`。`stop025` 只报告。 |
| 3 | θ_D 为 null（规则 D 无法标定） | **不接受**静默关闭：链路停下，报告用户；规则 D 关闭需用户批准。 |
| 4 | 精度安排 | 接受"selection 用训练精度（训练脚本不改），门用部署精度"。 |
| 5 | θ_q 打平 | 维持原预注册规则：打平时取更高的 θ_q。 |
| 6 | GT 选择 | 按 `bare_redo_gt_train_20261007_r1/PREREG_GT_V2_DECISIONS_ZH.md`：深度窗口 (0.03, 12) m，positives 用原始计数。 |
| 7 | cf_step 截断语义 | 确认"记录 step ≤ cf_step 的决策存在"，与 `cf_confirm_eval_v2_2` 一致。阶段 C 的结果是**采纳 C0**（`confirm_select.json` 的 `choice.adopted` = C0），`bare_outcomes_C.json` 中 changed_vs_C0 = 0，因此实际上不发生截断。 |

## 运行参数（写定）

- `CONFIRM_RULE=C0`
- `OUTCOMES=$R/publication/bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json`
- `SUCCESS_KEY=success_010m`
- `HEAD` 和 `THETA_D_SRC` 取 build-head 的最终中位 seed 头，以及它的 `dec_override_calibration_v2.json`。

## 运行顺序

check（已通过时）→ prepare → finetune → gate（停下，按第 1 条判定）→ rows → ruled（需要身份头和 θ_D）→ verifier → cleanup。

## M5 不采纳 M5t09 时

若 M5 采纳的不是 M5t09，就在采纳的策略下重新生成 verifier 行、Platt 和 θ_q：只做一次迭代，并在报告中说明。这一条是负责人决定，见闭环包的待定事项。
