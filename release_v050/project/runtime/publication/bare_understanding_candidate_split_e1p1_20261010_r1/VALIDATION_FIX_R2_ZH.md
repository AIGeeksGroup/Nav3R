# 验收计数字段订正（不改模型或评测）

全量回放 180 回合已完成，原控制器将 `rolled_back_merges==0` 错当成忠实回放必要条件，导致在正式评分前阻止继续。

原 R4 明确规定：采集时已经回滚的 merge 在 M0 忠实跳过；adopted 与 M0 包一致时也忠实跳过，否则应标记 policy-dependent invalid。原字段计数的是采集中被回滚的 merge，不是本轮回放引入的新回滚。

核查本轮、上一 AABB 同输入回放以及最初 IoU 回放，均有同样三个回合、共四次回滚（2/1/1）；180 回合 error 均为空。不能将已记录的回滚强行提交，也不能删除这些回合。

新隔离验收 `resume_validation_r2.py` 保留原控制器与失败状态不变，要求：

- 全部回合回滚数严格与历史原记录相同，新增回滚为 0。
- policy-dependent、invalid、GT、高分辨率与 error 严格为空。
- 每条有 inflow 的决策 M0 SHA/step/count 全通过。
- 全部 native 输出逐位等于旧缓存，180 回合、36 场景、1010 状态完整，无剔除。
- 子簇重新前向与至少 95% 保点仍严格验证。

通过后仅继续已有回放的 CPU 评分；不重训、不重跑 GPU 回放、不改变拆分规则、阈值、指标、GT 或样本。所有旧文件保留。原 `full_status.json=blocked_pipeline` 是保留的历史错误；新进度见 `resume_status_r2.json`。
