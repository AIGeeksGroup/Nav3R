# 导航闭环补遗：E1 与 E1+P1 续跑到全量 1000 回合（负责人，2026-10-11 约 20:00 UTC；写于续跑之前）

## 背景
- 原 E1+P1 包 `bare_redo_closedloop_e1p1_20261008_r1` 按 ADDENDUM_2 停在 783 个完整记录。主闭环包 `bare_redo_closedloop_20261007_r1` 的 E1 停在 761 个。
- ADDENDUM_2 规定的唯一一次配对分析已于 2026-10-11 约 19:10 UTC 完成，目录为 `bare_redo_closedloop_e1p1_20261008_r1/analysis_final_20261011/`：
  - 配对 n=752；
  - e1p1 − E1，标准 SR@0.10：+3.86 pp [+1.64, +6.46]，p=0.002。
  - 该结果保持原样。
- 用户 2026-10-11 要求"导航也只跑了 700 多个回合，补一下"，即补齐 val selection1000 的全部回合。

## 做法：新包续跑，旧包只读
- 新包 `bare_redo_closedloop_c1000_E1_20261011_r1`：主闭环调度器 `run_redo_closedloop_v1_1.py` 的副本。只运行 E1 臂（`schedule --arms E1`）。head_q_dec 和 p3mh 不续跑。
- 新包 `bare_redo_closedloop_c1000_e1p1_20261011_r1`：e1p1 调度器 `run_redo_closedloop_e1p1_v1.py` 的副本。
- 副本只有以下改动，每处替换都断言恰好匹配一次：
  1. 把对应旧包中已有完整记录的 identity 视为已完成（只读旧包 records，`complete_merged()`），只排队缺失回合；
  2. /dev/shm 请求目录改为新名字；
  3. e1p1 副本的共享显存记账额外包含 c1000_E1 新包的进程和在途分片。
- 组件、代码根、runner 入口、worker 入口、选择文件、协议、阈值全部不变：
  - setup 用旧包的 `components.json`（sha e1e59dfcf63e）/ `components_e1p1.json`（sha ac26da2ebcdf），只读路径；
  - byte-identical 文件由 setup 按原 sha 校验。
- 排队顺序不变：selection1000，ORDER_SEED 20261007，每 4 回合一块。缺失回合包括旧包中被停止的分片里没完成的回合。
- OOM 只重排缺失索引；其他失败停链诊断，不剔除回合。
- 正式续跑前各跑一个 smoke（`runs/smoke_*`，永不计入），重跑旧包中已完成的回合，与旧记录比对结果，记录一致性。

## 分析（续跑完成后只做一次）
- 分析集：E1（旧主包 + c1000_E1）与 e1p1（旧 e1p1 包 + c1000_e1p1）都有完整记录的全部配对回合，目标为 1000 对。同一 identity 若重复出现，取旧包记录。
- 主对比与统计方法不变：
  - 标准 SR@0.10；
  - 场景簇 bootstrap 10,000 次；
  - 场景符号翻转 200,000 次；
  - 95% CI 下界 > 0 才算正结果；
  - 同时报告 SPL、StopSR@0.25、half0/half1、各类别。
- 论文全量 val 一栏报告 1000 对结果；752 对的一次性分析作为预注册记录同时披露。
- **披露：** 续跑决定是在看到 752 对正结果之后做出的，属于结果后的样本扩充，存在可选停止风险。两次结果都报告，不择优。若 1000 对 CI 下界 ≤ 0，如实报告"全量未达预注册正结果标准"，不再继续加样本。
- 输出目录：新包 `bare_redo_closedloop_c1000_e1p1_20261011_r1/analysis_c1000/`。旧包任何文件不改。
