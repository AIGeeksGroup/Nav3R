

## 定稿决定（负责人，2026-10-07 约 18:50 UTC，写于任何正式闭环结果之前）

以上草案逐字生效。补充与更正如下：

1. **多重比较**
   - 两个主要对比都报告原始的 bootstrap CI 和符号翻转 p 值，同时报告 **Holm 校正后的 p 值**（共 2 个检验）。
   - 结论依据 CI；Holm 校正后的 p 值一并列出。

2. **文件与版本更正**
   - verifier、calibration、theta_q 的实际来源是 `bare_redo_p1_20261007_r1/runs/verifier_v2_1_purity30/`。这是 build-p1 v2_1，即审阅 RISK-2/3/4 的修复版本；草案中写的是 v2 目录。
   - 记忆策略的来源是 `bare_redo_m5select_20261007_r1/runs/mh_eval_v2_3.json`。
   - 运行使用 v1_1 文件：`components_v1_1.py`、`run_redo_closedloop_v1_1.py`、`redo_closedloop_validate_v1_1.py`、`smoke_driver_v1_1.py`。

3. **组件取值**：`components.json`（sha e1e59dfc…）由 `fill_closedloop_components_v1.py` 从各产物读取，并固定 sha：

   | 组件 | 取值 |
   |---|---|
   | 确认规则 | C0（阶段 C 的 CI 门没有通过，保留 C0） |
   | M1/M2 | τ 1.0，L −2.837299108505249，L_v −2.837299108505249 |
   | 身份头 | s_q_mlp_s777（sha d61896e6…） |
   | θ_D | −2.452245521545417 |
   | S1 | s1_ft_v2（启动门通过） |
   | verifier | seed 123 |
   | Platt | a 0.3573775190704389，b −1.1643000513971726 |
   | θ_q | 0.3 |
   | 记忆策略 | M5t09（在 train TA 门上再次被采纳） |

4. **arm 名称**：p3 arm 在本包中名为 `p3mh`，记忆策略为 M5t09。

5. **文件记录**：本定稿文件在 18:48 第一次写入时出了错——ssh 双引号里的反引号被远端 shell 执行，导致本节的文件名丢失。现已删除重建，内容以本版为准。当时的错误写入没有被任何程序使用，`setup` 也尚未执行。
