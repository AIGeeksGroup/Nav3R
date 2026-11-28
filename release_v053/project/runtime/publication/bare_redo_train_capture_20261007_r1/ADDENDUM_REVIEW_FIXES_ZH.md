# 补遗：独立审查后的修正（2026-10-07，全量采集启动前）

依据：独立审查 `review-capture` 的结论。审查认为 C0 采集没有阻塞性问题；冒烟测试 2/2 通过，从记录重算 C0 计数和 BFIX 谓词，0 处不一致。

以下修正都不改变 C0 采集的行为：

1. `redo_runner_entry_v1.py`：
   - 确认规则改用 `repr` 嵌入，原来用 JSON 字面量，遇到 null 或 Infinity 会触发 NameError（潜在 bug B1）；
   - 按变体逐一校验 prm 参数；
   - 补上 `import math`。
2. `run_redo_capture_v1.py`：
   - `complete()` 改为显式传入 arm，修复冒烟统计问题（B2）；
   - 记账时只把本包 shard 进程算作"本方"，避免和同一用户的其他作业混在一起超额分配显存（RISK 3）；
   - 审计里出现任何异常都会停止派发新任务，等待诊断（RISK 8）；
   - code_sha256 补上 `nav3r/navigation/mtu3d_objectnav.py` 和 `third_party/MTU3D/hm3d-online/data_utils.py`（RISK 7）。
3. `redo_capture_validate_v1.py`：
   - 新增 BFIX-b 检查：物体目标之后不应出现 budget 重决策；
   - 新增 BFIX-a 检查：回退判定与预设谓词一致；
   - 新增 C0 计数的重算校验；
   - 默认跳过 `smoke_*` 目录（RISK 5、RISK 2）。

留到下游处理的事项：

- 反事实评估器要能识别 BFIX，并改指向本包（RISK 1）；
- 打包时只认 `cap_train_chunk*` 目录下完整记录的 identity，并去重（RISK 2）；
- 头缓存打包时增加 G0′ 检查：用冻结的 ground head 作用于 qfeat，结果与记录的基线 logits 对比（RISK 4）；
- 字段 `planner_*` 现在可能为 null（RISK 6）。
