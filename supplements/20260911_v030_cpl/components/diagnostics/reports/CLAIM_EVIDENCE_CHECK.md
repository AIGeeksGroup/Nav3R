# Claim–Evidence Check

审计日期：2026-09-01

| 可用主张 | 直接证据 | 代码/配置 | 判定 |
|---|---|---|---|
| v182 点云融合在离线 held-out-train 三种子均为正 | `v182_three_seed_aggregate.json` 及三个 training report | 恢复包 `code_snapshot/`、`paths.env.example`、release manifest | 支持；限离线方向门 |
| v191 fresh320 严格 Stop-SR@0.25 提升 +10.3125 pp | `results/e0_stop_latency/e0_stop_latency_analysis.json` | `code/analyze_stop_latency_e0.py`、固定 v191 selection | 支持；14 场景 episode-level fresh |
| 场景聚类 CI 支持 v191 correct 优于 baseline | E0 JSON 中 `scene_equal_weight.stop_sr_025_strict` | 同上；100,000 bootstrap | 支持 |
| 点云分支可被严格归零并回到 baseline | v189 `summaries.ptv3_zero == summaries.baseline` | v189 冻结对照 launcher、chain/video audit | 支持 |
| 正确点云优于坐标打乱 | v189 correct-vs-coordinate，SR@0.25 +22.7273 pp | v187 coordinate 预注册和链路审计 | 支持；66 episode proximity 口径 |
| 正确重建优于 raw RGB-D | v189 66 条与 E0 320 条 correct-vs-raw | v189/v191 分析器 | 支持 |
| v183 保守仲裁对当前在线成绩重要 | E1 no-v183 使 Stop-SR@0.25 降低 18.1818 pp | E1 单变量预注册、相同 adapter/task SHA、66 条配对 | 支持 |
| every-observation 没有二值导航收益且提交更多 | E2 clean r2 66/66：所有二值指标 66 tie；map commit 6,796→12,578 | E2 单变量预注册、完整链路/公式/视频审计、配对 action audit | 支持；连续轻微退化仅由 1 条分叉轨迹贡献，不能夸大为显著更差 |
| seed42/777 在线表现 | E5 仅静态可行性审计 | — | **不支持，未运行** |
| E3 显存、E4 置信度效果 | 只有预注册与准备资产 | — | **不支持，未运行** |
| 完全未见 HM3D 场景泛化 | v191 fresh320 仍为 v187 相同 14 场景 | — | **不支持** |

## 指标命名约束

- `prox_025_leq`：最终距离 ≤0.25 m，不要求调用 STOP；旧 v187/v189/v191 的 `success_025m` 属于此类。
- `stop_sr_025_strict`：调用 STOP 且最终距离 <0.25 m；E0 主表采用此定义。
- 两者数值接近不代表定义相同，正文和表头不得只写模糊的 `SR@0.25`。

## 结论

主张—证据映射通过。所有未完成或超出样本设计的强主张已明确拒绝。
