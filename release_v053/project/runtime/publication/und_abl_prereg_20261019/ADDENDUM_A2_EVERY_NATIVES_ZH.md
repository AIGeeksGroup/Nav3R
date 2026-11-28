# 附录 A2：EVERY 重采集的 MTU3D 原生输出检查改为诊断（2026-10-19，看任何 EVERY 读出结果之前写定）

接在定稿 A（`PREREG_UND_ABLATIONS_FINAL_A_ZH.md`，sha 5f7d9d6d）之后，是对附录 A3 第 2 条的修改。

## 经过
- EVERY 重采集完成 19 个回合后，`und_every_chunk0004_g7` 中有一个回合未通过 v1 校验，调度器随即停止新启动。
- 这个回合与原采集完全一致的部分：动作序列、决策步、决策数、停止、每帧观测哈希（frame keys）、候选集合。
- 不一致的部分：MTU3D 原生输出，查询位置最大差 6.35 m，ground logit 最大差 16.3，8 个决策中有 3 个的基线答案不同。
- `und_every_chunk0008_g6` 的情况相同，只是原生输出超出容差，查询位置差 3.9e-4。
- 原因是 MTU3D 自身的 GPU 非确定性；观测与路线完全相同。

## 决定
- EVERY 读出把**原采集**的 MTU3D 原生输出交给 P1 和评分，新采集只提供点图（committed merges）。因此原生输出是否一致不影响读出的有效性。
- **硬性条件**（任一不满足即不通过）：
  - 动作序列、决策步、决策数、停止与步数、每帧观测哈希完全一致；
  - 写入计划为 every_observation，且 requests_without_commit = 0；
  - 写入流完整：每个决策都有同状态行；原采集有写入文件的决策，新采集也必须有；事务记录一致。
- **只记录、不拦截**：原生输出差值（是否在原容差内）、候选集合是否相同、基线答案是否相同、新采集在原采集无写入的决策上多出的写入。
- 这些诊断计数在结果中逐项报告：超容差回合数、基线答案不同的回合数与决策数。
- 写定时还没有任何 EVERY 读出结果。

## 读出修正
- `replay_abl_v1_2.py` 对每个运行只采用其最新校验记录中通过的回合。
- 原因：OOM 中断后重采的回合会在两个运行目录中各出现一次，v1 在这种情况下会因"duplicate every pair"中止。修正只影响重复记录的选取，不改变任何数值逻辑。

## 冻结的新文件
- 清单：`bare_und_fixed_abl_ext360_20261019_r1/build/BUILD_MANIFEST_v1_1_20261019.json`，sha256 1e5b834756e36b4dbf6cea82312d593b4e87bcbee9612926fd371108879c68f3。
  - 补充：`BUILD_MANIFEST_v1_1_20261019_addendum.json`（sha e2ff39ac…），含去掉 CRLF 后的干净 diff。
- 采集侧：`validate_every_v1_1.py`（ac8e7cc5…）、`run_every_capture_v1_1.py`（c5348a04…），配置 `package_config_every_v1_1.json`（4725bfc7…）。
- 读出侧（只用于 EVERY 组）：`every_natives_v1_1.py`（8697d2a2…）、`replay_abl_v1_2.py`（d32b309e…）、`validate_abl_v1_1.py`（215164ab…）、`run_abl_pipeline_v1_2.py`（9393be3b…），输出写到 `arms/every_v1_2_r1`。
  - `replay_abl_v1_1.py` / `run_abl_pipeline_v1_1.py` 已作废，不使用。
- 冻结的 v1 文件一律未改。其他所有组（含 RAW）继续使用冻结的 v1 代码。
- 分析时 EVERY 组的评分目录取 `arms/every_v1_2_r1/scores`。
