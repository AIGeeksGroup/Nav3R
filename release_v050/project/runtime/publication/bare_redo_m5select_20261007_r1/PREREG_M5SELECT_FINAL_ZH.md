# M5 记忆策略重选：预注册定稿（负责人确认，2026-10-07 约 17:45 UTC；写于 replay 和 eval 之前）

本文件定稿 `PREREG_M5SELECT_DRAFT_v2_3_ZH.md`，sha 见 `sha256_prereg_m5select_final.txt`。草案全文逐字生效；v2_4 链只把 fill 的 P1 来源改为 build-p1 v2_1 的输出目录，规则不变。

## 负责人已确认的事项（草案 §6 及补充 D1–D10）

| 事项 | 决定 |
|---|---|
| 导航代理门 | 用 F1 / 部署语义：决策 index < 4 的插入不起作用。v1 语义只报告。 |
| 正样本 | `positives`（v1 原始计数）。 |
| 纯度 | M5 选择沿用 v1 的"目标占比 ≥ 0.5"。对称规则只用于理解侧终点。 |
| M6 | 按 v1 近似处理，同时报告下界。 |
| TA 回合缺失 | 不允许；生产运行不加 `--allow-missing-ta`。 |
| 共享编码 | 开启。 |
| 规则 D 关闭 | 需要用户批准，本次不涉及（θ_D 已标定为 −2.452245521545417）。 |
| D9 bare 结果 | 取自 `bare_outcomes_C.json`（规则 C0，changed_vs_C0 = 0）。 |
| D10 截断 | OSG 和导航代理都只用记录 step ≤ cf_step 的状态。采纳的是 C0，所以实际不截断。 |
| 采纳 | 只看 train TA confirmation 门（用户决定 4）。如果没有策略通过，就保留 M0。val 闭环只作报告。 |

## 组件（由 fill 从已完成的产物读取并核对 sha）

| 组件 | 内容 |
|---|---|
| 身份头 | `bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s777/best_head.pt`（sha d61896e6…） |
| θ_D | −2.452245521545417（`dec_override/dec_override_calibration_v2.json`） |
| S1 backbone 与 pointsem 头 | `bare_redo_p1_20261007_r1/runs/s1_ft_v2/best_{backbone,pointsem}.pt`（门已通过） |
| verifier | `runs/verifier_v2_1_purity30/verifier_mlp_hand_ptv3.pt`（seed 123，sel AUROC 0.936） |
| Platt | a = 0.3573775190704389，b = −1.1643000513971726 |
| θ_q | 0.3 |
| 确认规则 | C0 |

## 已知局限（报告中说明）

- 本次比较偏向 M5t09 及其他 protect 类策略，因为 verifier、Platt、θ_q 都是用同一 S2 selection 上的 M5t09 行训练和选出的。
- S2 selection 被多处重复使用：θ_D、θ_q、verifier 和本次选择。
