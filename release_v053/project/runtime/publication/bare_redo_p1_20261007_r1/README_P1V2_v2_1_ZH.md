# P1/S1 点云分支训练流水线 v2_1（build-p1，2026-10-07）

**依据**：独立审查 review-redo 提出的 RISK-2、RISK-3、RISK-4 和 MINOR-3。

**修订方式**：
- 全部改动都放在**新文件** `*_v2_1` 中，v2 文件一字未动。
- `README_P1V2_ZH.md` 的其余内容继续有效，包括输入、v1→v2 改动、v2 测试和估算。
- 预注册以 `PREREG_P1V2_DRAFT_v2_1_ZH.md` 为准。
- 生产链改用 `run_p1v2_chain_v2_1.sh`。

## 新文件

| 文件 | 修复 | 内容 |
|---|---|---|
| `p1v2_1_rows.py` | RISK-2 | 按回合原子发布：先写 `.tmp_<id>/`，`done.json` 最后写入，再整体 rename。每行带 run_id。唯一的读取器 `load_rows` 做以下校验：run_id 一致、cfeat 为 0..n−1、行数与 done.json 相符、目录里没有旧 shard 文件 |
| `p1_stream_rows_v2_1.py` | RISK-2、MINOR-3 | 计算与 v2 相同，存储改用上面的 writer。启动时清理本 shard 残留的 .tmp_，续跑时跳过已发布的回合。场景不在 S2 切分里、replay、M0 sha、预处理任一出错都致命。提供测试开关 `--test-crash-after` |
| `p1_train_verifier_v2_1.py` | RISK-2 | 只经 load_rows 读取；训练配方不变 |
| `p1_calibrate_v2_1.py` | RISK-2、MINOR-3 | 以下三种情况都必须为 0，否则致命：positive 不是真实候选、没有标签行、step 不一致 |
| `p1_rule_d_flags_v2_1.py` | RISK-3 | 新增。逐决策计算 rule-D 标志，覆盖全部完整回合的全部决策，算法与 m5_ta_rows_v2 相同。θ_D 从 build-head 的 dec_override_calibration_v2.json 读取，并校验它对应的头 checkpoint sha |
| `p1_theta_q_v2_1.py` | RISK-3、RISK-4、MINOR-3 | `--rule-d` 必选，缺标志报错；`--rule-d-off-sensitivity` 只作报告，输出的 theta_q 为 null。bare 结果读 `bare_outcomes_C.json`：schema、`confirm_rule.adopted == --expected-confirm-rule` 和 identity 齐全都要校验；有 cf_step 时截断决策列表。按分区报告因覆盖不全而排除的回合 |
| `s1_prepare_clouds_v2_1.py` | MINOR-3 | 任何错误都致命，包括缺 GT 和 GT step 不一致。点云先写 `.npz.tmp` 再 `os.replace`，启动时清理残留 |
| `run_p1v2_chain_v2_1.sh` | | 新增 `STAGE=ruled`。verifier 阶段必须提供 OUTCOMES、CONFIRM_RULE 和 rule-D 文件，并额外跑一次规则 D 关闭的敏感性分析。rows 阶段任一 shard 失败时返回非零 |
| `tests/t_crash_resume_v2_1.py`、`tests/t_chain_v2_1.py` | | 测试，见下 |

**给 build-m5 的提醒**：路径变了。
- rows 在 `runs/rows_m5t09_v2_1/`；
- verifier 和 θ_q 在 `runs/verifier_v2_1_purity30/`；
- 原 components 模板指向的是 `runs/verifier_v2_purity30/`。

## 测试（GPU 5 小规模加 CPU；全部用合成标签和测试用 θ_D、outcomes，结果不得保留）

### 崩溃加续跑（`tests/t_crash_resume_v2_1.json`，PASS）

- **崩溃**：在第 2 个回合中途触发崩溃。进程以非零码退出；第 1 个回合已发布，第 2 个只留下 .tmp_。此时读取器只接受 1 个回合。
- **续跑**：结果为 2 个回合、0 个 .tmp_。第 1 个回合保留原 run_id，第 2 个回合换成新 run_id。决策 key 与干净运行完全一致。
- **损坏副本**：外来 run_id、旧 shard 文件、cfeat 长度不符三种情况都被拒绝。
- **簇级行**：与干净运行不完全相同（23 对 24 个簇），原因不是续跑。同一回合在两个全新进程里各跑一次，结果也不相同（`tests/t_crash_resume_v2_1_followup.json`），说明是 PTv3 自身的运行间非确定性；M5t09 的保护集会把概率反馈回去，进一步放大差异。

### 下游链（`tests/t_chain_v2_1.json`，PASS）

依次跑通 verifier、Platt、rule-D 标志（旧部署头加 −54.21，测试模式）、θ_q（生产模式，按分区报告覆盖排除，一回合被 cf_step 截断）。

以下负例都按预期失败：
- confirm rule 不符；
- outcomes 缺 identity；
- 缺 rule-D 行；
- `--rule-d` 和 `--rule-d-off-sensitivity` 两个都给或都不给；
- positive 不是真实候选。

敏感性模式输出的 theta_q 为 null。

### prepare v2_1

- 6 个点云，0 错误。
- GT 根目录不存在时，进程以退出码 1 停止，报"GT v2 cloud missing"，且没有写出任何文件。

### rule-D 标志的合理性

用旧头、θ −54.21 在当时 2,848 个 train 决策上计算，触发率 37.8%。部署时 val 上 hqd 的触发率是 13.5%。θ_D 按 selection 第 70 百分位标定，且头在 train 场景上过拟合（审计 m3），所以这个差距说得通，但**尚未与 build-m5 的输出交叉核对（UNVERIFIED）**。
