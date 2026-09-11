# 论文—实验—资产映射

唯一对应稿件为本目录 `paper/v030/root.pdf`，不是未来可能更新的 main 稿件。

表中“大数据组”描述原实验来源；最终交付已精简为非视频记录与训练标签/来源清单，5877个PT特征缓存、回放逐帧缓存不上传。以 `RELEASE_SCOPE.md` 和实际数据manifest为准。

| 论文位置 | 真实实验/样本 | 结果与复算入口 | 大数据组 |
|---|---|---|---|
| 表I、V-A 数据说明 | 3R-HM3D 51/6/6、主导航320、全量983、机制66 | `paper/v030/results.facts.json`、重建 `configs/data_splits`、`components/cpl_remote/selections` | 各组 selection；旧机独有集范围外 |
| 表II | Binary/Confidence；HM3D6 +7-Scenes18+NRGBD9 | `evidence/reconstruction/`；统一工具 `table_ii.json` | 逐序列指标保存在Git/HF补充证据；原始数据依赖见边界 |
| 表III、VI-B 主结果、VII latency | 历史v191新320×3，14场景 | `components/diagnostics/results/e0_stop_latency/`；统一工具 `table_iii.json` | `table_iii_primary320`，原视频按SHA复用历史HF |
| 表IV、摘要983数字 | v191_cpl，66+216+701，36场景×两个条件 | `components/cpl_local/reports/full983_r21_20260908/`；统一工具 `table_iv.json` | `table_iv_full983_and_figure4_mechanism66` |
| 图4、VI-C | 同66身份，10条件，36场景 | `components/cpl_local/results/mechanism66_stop025_20260908/analysis_stop025.json`；统一工具 `figure_4.json` | 同上；每组66；wrong平均先在回合内求三复本均值 |
| VI-D 准入质量 | correct320的39107次proposal | 历史v191 `diagnostics.json`及原决策日志 | `table_iii_primary320` |
| VI-C 同状态661零对照 | 661 Ground+661 Decision匹配状态 | CPL 原审计/修订配置和原始记录；注意独立轨迹旧门控失败保留 | 机制66组 |
| VI-D E1 | no-arbitration clean66 vs历史v187correct66；14场景 | `components/diagnostics/results/e1_no_v183_formal_disjoint_pairs_r1/` | `section_vi_d_diagnostics` |
| VI-D E2 | every-observation clean r2 66 vs原commit规则 | `components/diagnostics/results/e2_every_observation_formal_disjoint_pairs_r2/` | 同上；r1失败不得混入 |
| IV-E 两阶段训练 | source3000步/4075决策，gate1500步，1758 selection | 恢复包 `evidence/v182_offline/`；checkpoint/model SHA固定 | `section_iv_e_navigation_training`，5877个PT缓存+600个rollout视频 |
| 图1 | 定性camera sweep，非导航策略轨迹 | teaser生成脚本和实际source manifest | `paper_figure_sources` |
| 图2 | DoSbsoo4EAg训练场景，离线五视图真实head输出 | `v025_reconstruction_full_outputs_003`；不能用更早缺head输出的候选 | `paper_figure_sources` |
| 图3 | 已批准 mL8ThkuaVTM ep0，map42/decision43/candidate24 | `paper/v030/figure_source/navigation_refined/`；真实candidate非执行waypoint | `qualitative_replays`及`paper_figure_sources` |

## 数值口径

- 表III：StopSR@.10 和 StopSR@.25 使用 `<`；Prox@.25 使用 `<=` 且不要求STOP。
- 表IV/图4：.25补充统计使用 `stop_called AND final_dtg_m <= .25`；已查无精确边界样本。.10仍严格 `<.10`。
- SPL乘以原路径效率；SoftSPL/DTG沿用冻结定义。
- 表III/E1/E2的历史CI按场景均值等权；表IV/图4的主要CI保留回合权重。不可把不同加权口径的点估计和区间混配。
- 图4的11行显示值包含10真实条件和1个三复本均值；不是11个独立条件、不是198个独立wrong样本。

## 范围分层

1. **数值核验**：已有原始rollout记录→重新计算指标/CI；不需要模型、HM3D场景或GPU。
2. **冻结推理复跑**：同权重和协议→重新在Habitat运行；需要合法取得场景/官方依赖，统计结果不保证浮点环境下逐位轨迹复刻。
3. **重新训练**：需要训练集/教师缓存/初始化权重与冻结源码；导航缓存本次补充，旧机独有的完整重建训练原料不在本次范围。

报告只对实际做完的层级给出通过，不把第1层的成功表述成第3层已经完成。
