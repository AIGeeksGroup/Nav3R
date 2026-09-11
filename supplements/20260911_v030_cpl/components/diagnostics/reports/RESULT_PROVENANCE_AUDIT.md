# Result Provenance Audit

审计日期：2026-09-01

## 溯源链

```text
远程原始 JSONL / checkpoint / video
  → 逐文件路径、大小、SHA256 或冻结契约
  → 本地分析器 + selection + preregistration
  → analysis.json / summary.csv
  → COMPLETED_EXPERIMENTS_SUMMARY_20260831.json
  → 中文阶段报告和论文表
```

## 已核验来源

- v182：三种子 training report 和 `v182_three_seed_aggregate.json`；三套 adapter SHA 与共享 task adapter SHA 已记录。
- v187：66 条 baseline/correct、66 条 coordinate 的原始分析、chain/video audit 和 selection。
- v189：7 个新增控制组、每组 66 条；分析器对原始记录回放后与归档 JSON 字节级一致。
- v191：baseline/correct/raw RGB-D 各 320 条原始记录；E0 JSON 内逐文件记录路径、大小、行数和 SHA256。
- E1：远程 98 个文件、589,592,029 bytes；66 条记录和 66 个视频，逐文件 inventory 已落本地。
- E2：r1 不完整正式目录和隔离诊断目录分别 inventory；r2 从 index 0 完成 66/66，100 个文件和 66 个视频由新 inventory 逐文件约束；r1 不进入 r2 性能。
- E5：只读取不可变 runner、聚合报告和三套 adapter metadata，没有产生训练/测试结果。

`code/build_completed_delivery_summary.py` 不读取任何 Markdown 数字，只读取冻结机器 JSON，并把每个输入的 SHA256 写入总表的 `evidence_provenance`。

## 大文件策略

遵循用户要求，原始轨迹、权重、视频和数据不复制到本地。`remote_assets/REMOTE_ASSET_MANIFEST.tsv` 是本地到远程资产的入口；目录级资产使用逐文件 inventory、规范化 manifest 或冻结契约进行约束。

## 结论

进入本阶段主结论的数字均可追溯到机器结果。E2 r2 的零/轻微负向结果也完整保留；未完成 E3b/E4 没有被填入零值、估算值或手工推断值。
