# Final Phase-Delivery Audit

审计日期：2026-09-01  
审计对象：`new_experiments_20260831` 中截至当前已经完成的实验，不是 E0–E5 原计划的最终全量结项。

## 交付判定

**PASS — completed-experiments phase delivery**  
真实性等级：**TRACEABLE_WITH_MINOR_GAPS**

## 自动验收结果

- v182/v187/v189/v191 恢复包 `verify_release.py`：PASS；
- 本目录 Python 代码 `compileall`：PASS；
- JSON 文件：237 份，全部可解析，0 份损坏；
- 机器总表成功从 13 份冻结结果、审计或预注册证据重建；
- 总表复核值：v182 Ground 三种子均值增益 0.0064467197573，E0 严格 Stop-SR@0.25 增益 0.103125，场景 CI `[0.04968944099,0.15969899666]`；
- E2 总表状态为 clean r2 完成；二值指标零差异与轻微连续退化如实进入结果；
- E1 远程 inventory：98 文件、66 记录、66 视频，状态 verified；
- E2 r1 incomplete、isolated diagnostic 与 clean r2 分开建 manifest；clean r2 inventory 为 100 文件、66 条记录、66 视频、524,344,498 bytes；
- 本地目录不存在模型权重、HM3D 场景或完整在线视频集合；大资产按要求留在远程/HF。

## 交付内容核验

| 类别 | 状态 |
|---|---|
| 完整中文阶段报告 | 已交付 |
| 一键复现入口与命令 | 已交付 |
| v182/v187/v189/v191 真实恢复包 | 已交付 |
| E0/E1 代码、配置、派生结果和报告 | 已交付 |
| E2 clean r2 完整结果 | 已交付；66/66 记录、66/66 视频、配对行为和机制审计 |
| E2 r1 失败证据与隔离复现 | 已交付，明确不进入性能 |
| E5 可行性审计 | 已交付，明确未运行性能实验 |
| 机器可读统一总表 | 已交付 |
| 主张、来源、设计、代码一致性审计 | 已交付 |
| 本地逐文件 SHA256 manifest | 已交付 |
| 远程大资产索引 | 已交付；E3/E4 保持 pending |

## 未纳入本阶段完成项

- E3 peak-memory profiling（archived-log latency 已完成）；
- E4 confidence intervention；
- scene-pristine 在线扩展；
- seed42/777 的新预注册闭环在线实验；
- 第三方全新机器 clean-room 端到端复现。

这些项目没有被悄悄删除，也没有用估算值填充；它们在 README、完整性审计和远程 manifest 中保持显式状态。

## 交付入口

1. `reports/COMPLETED_EXPERIMENTS_DELIVERY_REPORT_ZH_20260831.md`
2. `REPRODUCE_COMPLETED_EXPERIMENTS.md`
3. `results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json`
4. `LOCAL_DELIVERY_MANIFEST.tsv`
5. `remote_assets/REMOTE_ASSET_MANIFEST.tsv`

结论：该目录已经可以独立交给同事阅读、核对数字、获取大资产并复算已完成实验；不能把它描述成全部补做计划已经结项。
