# Experiment Completeness Audit

审计日期：2026-09-01

| 实验 | 计划单位 | 完成单位 | 完整性 | 性能可解释 |
|---|---:|---:|---|---|
| v182 offline | 3 seeds | 3 seeds | 完整 | 是，限 held-out-train |
| v187 main | 66×2 | 66×2 | 完整 | 是 |
| v187 coordinate | 66 | 66 | 完整 | 是 |
| v189 新控制 | 7×66 | 7×66 | 完整 | 是 |
| v191 fresh | 3×320 | 3×320 | 完整 | 是 |
| E0 | 对 3×320 重算 | 3×320 | 完整 | 是；无新轨迹 |
| E1 | 66 treatment + immutable control | 66+66 | 完整 | 是 |
| E2 formal r1 | 66 | 48 | **不完整** | **否** |
| E2 isolated r2 | 2 arms×1 identity | 2×1 | 完整 | 仅运行时诊断 |
| E2 formal clean r2 | 66 treatment + immutable control | 66+66 | 完整 | 是；零/轻微负向 schedule 消融 |
| E3 archived-log latency | v191 3×320 | 3×320 | 完整 | 是；限冻结运行经验开销 |
| E3 peak-memory | 12×2 paired episodes | 0 | 未执行 | 否 |
| E4 | 预注册 confidence panel | 0 | 未执行 | 否 |
| E5 | 静态 admission audit | 1 audit | 完整 | 不是性能实验 |

E2 r1 的两个中止视频没有伪装成完整 episode；18 个缺失 selection index 在机器审计中逐项列出。clean r2 不复用 r1，从 index 0 完成 66/66 和 66 视频。E3 的 latency 与 peak-memory 被拆开：前者已有原始日志，后者只有准备文件。E4 的准备文件保留是为了后续运行，但阶段报告不会把“代码就绪”称为“实验完成”。

结论：E0、E1、E2 已形成完整实验结果；作为原始 `NEW_EXPERIMENTS_PLAN` 的最终全量交付仍缺 E3b/E4。
