# E1：移除 v183 active-class arbiter 单变量消融

完整性状态：`passed`。本报告由冻结 `analysis.json` 自动生成，
不依据结果方向筛选样本、阈值或指标。对照是同一冻结 selection 上的 immutable v187 correct。

## 协议与范围

- episode：66；场景：14。
- bootstrap：100000 次，按场景等权重。
- treatment：`移除 v183`；control：`immutable v187 correct`。
- chain audit：`passed`；video audit：`passed`。

## 导航结果

差值列统一写成 benefit：高者优指标为 treatment-control，最终 DTG 为 control-treatment，因此正值始终表示 treatment 更好。

| 指标 | immutable v187 correct | treatment | benefit（正=更好） | 场景等权 benefit 95% CI | rescue / harm / tie |
|---|---:|---:|---:|---:|---:|
| STOP-SR@0.10 | 19.6970% | 13.6364% | -6.0606 pp | [-14.2857 pp, +7.5000 pp] | 5 / 9 / 52 |
| STOP-SPL@0.10 | 3.9927% | 2.7111% | -1.2817 pp | [-3.3010 pp, +0.8783 pp] | 8 / 9 / 49 |
| STOP-SR@0.25（Habitat `<`） | 60.6061% | 42.4242% | -18.1818 pp | [-30.0000 pp, +0.7143 pp] | 5 / 17 / 44 |
| STOP-SPL@0.25（Habitat `<`） | 15.7803% | 11.4537% | -4.3267 pp | [-9.6477 pp, +0.6268 pp] | 17 / 27 / 22 |
| STOP-SR@0.25（MTU3D `<=`） | 60.6061% | 42.4242% | -18.1818 pp | [-30.0000 pp, +0.3571 pp] | 5 / 17 / 44 |
| STOP-SPL@0.25（MTU3D `<=`） | 15.7803% | 11.4537% | -4.3267 pp | [-9.6462 pp, +0.6076 pp] | 17 / 27 / 22 |
| Prox@0.25（无 STOP） | 60.6061% | 42.4242% | -18.1818 pp | [-30.0000 pp, +0.3571 pp] | 5 / 17 / 44 |
| ProxSPL@0.25（无 STOP） | 15.7803% | 11.4537% | -4.3267 pp | [-9.6405 pp, +0.6228 pp] | 17 / 27 / 22 |
| SoftSPL | 18.0989% | 14.1053% | -3.9937 pp | [-8.6867 pp, +0.2578 pp] | 24 / 35 / 7 |
| 最终 DTG（m） | 2.379371 | 3.672867 | -1.293496 | [-1.902876, -0.252788] | 33 / 31 / 2 |
| STOP 调用率 | 93.9394% | 83.3333% | -10.6061 pp | [-17.1429 pp, -1.7857 pp] | 3 / 10 / 53 |

## 机制计数

| 计数 | immutable v187 correct | treatment |
|---|---:|---:|
| 决策数 | 1082 | 714 |
| 点分支激活决策 | 1082 | 714 |
| 点分支改变 argmax | 0 | 309 |
| v183 审计存在决策 | 1082 | 0 |
| v183 接受点分支 | 696 | 0 |
| v183 拒绝点分支 | 386 | 0 |
| 导航动作数 | 12644 | 14232 |
| 重建更新请求数 | 12578 | 14166 |
| 仅推进状态请求数 | 0 | 0 |
| 地图提交数 | 6796 | 7766 |
| 纯旋转地图提交数 | 0 | 0 |

## 完整性门与解释边界

- `identity_exactness`：`True`。
- `single_variable_contract`：`True`。
- `archived_metric_formulas_recompute`：`True`。
- `adapter_sha_is_v182_seed123`：`True`。
- `task_adapter_sha_is_frozen`：`True`。
- ZPlusM 汇总文件：`treatment_zplusm_summary.json`；顶层字段：combined, episodes, schema。
- E1 只能回答 active-class arbiter 的移除效应；E2 只能回答地图提交 schedule 的效应，不能写成移除了全部 transaction。
- 指标方向无论正负都必须保留；smoke 不作为性能证据。

## 文件溯源

- 分析：`paper\icra2027\versions\v011\new_experiments_20260831\results\e1_no_v183_formal_disjoint_pairs_r1\analysis.json`
- 链路审计：`paper\icra2027\versions\v011\new_experiments_20260831\results\e1_no_v183_formal_disjoint_pairs_r1\treatment_chain_audit.json`
- 视频审计：`paper\icra2027\versions\v011\new_experiments_20260831\results\e1_no_v183_formal_disjoint_pairs_r1\treatment_video_audit.json`
- ZPlusM 运行汇总：`paper\icra2027\versions\v011\new_experiments_20260831\results\e1_no_v183_formal_disjoint_pairs_r1\treatment_zplusm_summary.json`
