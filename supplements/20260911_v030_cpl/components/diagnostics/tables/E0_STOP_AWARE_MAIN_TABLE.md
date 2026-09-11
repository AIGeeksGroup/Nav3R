# E0：fresh320 STOP-aware 主表

数据来自每组 320 条冻结 v191 原始轨迹、14 个 HM3D 场景；所有值由 `code/analyze_stop_latency_e0.py` 从 raw JSONL 重算。

| 条件 | STOP-SR@0.10 | STOP-SPL@0.10 | STOP-SR@0.25 `<` | STOP-SPL@0.25 `<` | Prox@0.25 `<=` | ProxSPL@0.25 `<=` | SoftSPL | 最终 DTG（m） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen MTU3D baseline | 20.0000% | 4.4746% | 41.5625% | 9.0258% | 41.8750% | 9.0356% | 14.5517% | 3.113644 |
| Nav3R correct（v182 seed123） | 22.5000% | 5.2226% | **51.8750%** | **12.3319%** | **52.5000%** | **12.3804%** | **16.4360%** | **2.769240** |
| Raw RGB-D | 19.3750% | 4.5737% | 40.6250% | 8.9351% | 41.2500% | 8.9503% | 14.6790% | 3.128371 |

| 配对比较 | STOP-SR@0.25 增益 | 场景等权点估计 | 场景聚类 bootstrap 95% CI | STOP-SPL@0.25 增益 | 最终 DTG 降低 |
|---|---:|---:|---:|---:|---:|
| Nav3R correct − baseline | +10.3125 pp | +10.2763 pp | `[+4.9689,+15.9699] pp` | +3.3061 pp | 0.344404 m |
| Nav3R correct − Raw RGB-D | +11.2500 pp | +11.2221 pp | `[+5.9147,+16.8400] pp` | +3.3969 pp | 0.359131 m |

注：`Prox@0.25` 是 released MTU3D 的无 STOP 邻域到达口径；论文主张 Habitat success 时应使用表中的 STOP-aware 指标。完整审计、rescue/harm 与延迟见 `reports/E0_STOP_AWARE_025_AND_LATENCY_REPORT.md` 和 `results/e0_stop_latency/e0_stop_latency_analysis.json`。
