# Nav3R ICRA 2027 v011 补做实验交付目录

本目录落实 `../NEW_EXPERIMENTS_PLAN_20260831_ZH.md`。它只保存论文实验所需的代码、配置、预注册、轻量结果、统计表、图和报告。HM3D、模型权重、原始轨迹 JSONL 与视频不复制到本地；这些大文件在远程镜像目录中集中整理，本目录通过相对路径、大小与 SHA256 引用。

## 已完成实验阶段交付入口

- 完整中文报告：`reports/COMPLETED_EXPERIMENTS_DELIVERY_REPORT_ZH_20260831.md`
- 复现说明：`REPRODUCE_COMPLETED_EXPERIMENTS.md`
- 机器可读总表：`results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json`
- 主张—证据审计：`reports/CLAIM_EVIDENCE_CHECK.md`
- 阶段真实性结论：`reports/EXPERIMENT_TRUTHFULNESS_VERDICT.md`
- 最终目录验收：`reports/FINAL_DELIVERY_AUDIT.md`
- 本地逐文件哈希：`LOCAL_DELIVERY_MANIFEST.tsv`

这是“截至 2026-09-01 已完成实验”的阶段交付。E2 r2 已从头完成 66/66；E2 r1 的 48/66 部分轨迹、未执行的 E3/E4 或 E5 未运行的种子不会被写成性能结果。

## 交付边界

- 本地：代码、测试、launchers、配置、selection、预注册、派生 JSON/CSV、表格、图、报告、远程资产清单。
- 远程：原始 JSONL、完整视频、模型权重、任务头、HM3D/Habitat 数据和运行环境。
- 所有论文数值必须能由本目录代码从远程原始记录重新计算；不得从聊天记录或手工表格抄写。

## 实验包

- `E0`：从 v191 原始 3×320 条轨迹重算 STOP-aware 0.25 m 指标，并提取延迟。
- `E1`：固定 66 条 selection，移除 v183 active-class arbiter 的单变量消融。
- `E2`：固定 66 条 selection，把地图提交 schedule 从 `defer_commit_until_translation` 改为 `every_observation`；第一轮失败不完整单独保留，clean r2 已完整重跑 66/66。
- `E3`：从 v191 原始日志提取延迟，并预先固定 12 条 episode，对 baseline/Nav3R 做 GPU/CPU 峰值内存 profiling。
- `E4`：可选的六通道连续置信度输入干预；不改变通道数和冻结权重。
- `E5`：检查 v182 seed42/777 是否能被当前不可变在线 runner 直接加载。静态审计确认当前 runner 只接纳聚合报告预选择的 seed123，因此不修改验收规则、不启动伪装成同协议的 GPU 实验。

每个实验的真实结果无论方向如何均保留。smoke 只检查基础设施，不用于挑选样本、阈值或 stopping rule。

## 前置真实性恢复

v182、v187、v189、v191 的真实代码、权重引用、原始分析输入和小样本运行已完成恢复与复核。增量订正发布在 GitHub 分支 [`agent/publish-v182-v191-recovery-20260831`](https://github.com/AIGeeksGroup/Nav3R/tree/agent/publish-v182-v191-recovery-20260831/eval/objectnav_v182_v187_v189_v191_recovery_20260831)，提交为 `b6c7b4f2e43927d68e9f1437cf8cc4a390d0b600`；既有发布目录与分支没有被覆盖。

## 当前状态（2026-09-01）

- `E0`：完成，全部审计门通过；STOP-aware SR@0.25 从 41.5625% 提升到 51.8750%（+10.3125 pp），14 场景聚类 bootstrap 95% CI 为 `[+4.9689,+15.9699] pp`。
- `E1`：完成且全部审计通过。移除 v183 后 STOP-SR@0.25 从 60.6061% 降到 42.4242%（−18.1818 pp），说明该保守仲裁在冻结 66-episode 面板上具有实质作用。
- `E2`：clean r2 已完成 66/66 记录、66/66 视频和全部审计。`every_observation` 将 map commit 从 6,796 增至 12,578（+85.08%），新增 5,786 次纯转向提交，但所有二值导航指标与 v187 control 相同；仅 1/66 条 primitive action trace 分叉，SoftSPL 轻微下降 0.000323、DTG 平均恶化 0.0251 m。详见 `reports/E2_EVERY_OBSERVATION_FORMAL_R2_REPORT_20260901.md`。r1 失败仍见原失败审计，不参与 r2 数值。
- `E3`：延迟重分析已随 E0 完成；12 条配对峰值内存 profiling 的代码、selection、预注册和审计脚本已冻结，但尚未运行。
- `E4`：数据、隔离环境、四组置信度干预代码和预注册已冻结，等待 GPU 窗口。
- `E5`：可行性审计完成，结论为 `not_eligible_under_immutable_runner`，不是性能失败。

## 远程镜像目录

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/
  physbench_nav3r_objectnav_20260814/runtime/publication/
  icra2027_v011_new_experiments_20260831/
```

`remote_assets/REMOTE_ASSET_MANIFEST.tsv` 已列出已完成实验的未下载资产；其中 E3/E4 行保留 `pending`，表示计划内实验尚未执行。`reports/FINAL_DELIVERY_AUDIT.md` 给出本阶段交付的完整性结论。
