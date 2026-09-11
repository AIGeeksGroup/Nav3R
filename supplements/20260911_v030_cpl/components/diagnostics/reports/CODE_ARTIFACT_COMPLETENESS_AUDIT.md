# Code and Artifact Completeness Audit

审计日期：2026-09-01

## 本地已包含

- v182/v187/v189/v191 的第一方代码快照、历史入口、launcher、分析器、配置、预注册和轻量 evidence；
- E0/E1/E2/E3/E4/E5 的相关代码、selection、预注册或审计输出；E2 clean r2 另含完整指标、链路、视频、ZPlusM 和逐动作配对审计；
- 主报告、机器可读总表、表格、真实性恢复报告和逐文件本地 manifest；
- 远程权重、原始轨迹、视频和数据的路径、大小与 SHA/契约索引。

## 按设计不在本地

- HM3D/HM3D-Semantics 与 Habitat ObjectNav-v2 数据；
- MTU3D、Sonata/PTv3、ZPlusM、MVSplat、FastSAM 公共或受许可权重；
- v182 三套 adapter、共享任务头和 117 GB 可再生训练缓存；
- v187/v189/v191/E1/E2 原始 JSONL 与视频。E2 clean r2 的 100 个远程文件由逐文件 inventory 约束，其中包括 66 条 JSONL 记录和 66 个视频；

这些资产不是“未知缺失”：均有公开获取说明、HF 发布目录或 H100-1 远程清单。E3/E4 对应的 `pending` 资产代表实验未执行，不是交付损坏；E2 r1 的失败资产和 clean r2 的正式资产也保持物理与清单隔离。

## 复现等级

- 指标与报告复算：完整。
- 已有原始轨迹的分析重放：完整，需挂载远程/HF 大资产。
- 完整 Habitat 重新运行：代码和协议已交付，但依赖受许可数据、GPU 环境及外部权重。
- 从全新机器做第三方 clean-room 验收：尚未执行。

结论：满足当前“代码本地、数据权重远程”的交付约束。
