# v030 实现核对记录

此记录补充交付审计，不替代主文方法定义。未训练新模型，未补充导航 rollout。

## 门控结构

`publication/objectnav_v187_v189_v191_cpl_20260901/code/nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py` 的 87–110、184–221 行定义两个无偏置 768→16 投影、一个有偏置 32→32 质量投影、82→32→1 GELU MLP。三个 LayerNorm 无仿射参数。

输入拼接：32维质量投影 + 16维查询投影 + 16维残差投影 + 16维查询/残差逐元素乘积 + 两个 log(1+范数)标量，共82维。

参数量：2×768×16 + (32×32+32) + (82×32+32) + (32+1) = **28,321**。原稿的总数正确，遗漏的是前置投影。

原始质量向量由13维候选统计、12维相对候选统计、6维重建质量和1维可用性构成，见同目录 `mtu3d_ptv3_early_quality_gate_v178.py` 的39–64、278–328行。

## 两阶段训练

正式运行证据在 `paper/icra2027/versions/v011/new_experiments_20260831/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/evidence/v182_offline/` 的 `source_formal_r2_seed123_training_report.json` 与 `gate_formal_r2_seed123_training_report.json`。执行分支为 v182，虽然共用程序文件沿用 v44 文件名。

Ground 为教师类别内正例概率总和的负对数；Decision 为类别交叉熵。辅助排序比较最弱正例和最强全局负例，权重0.5、间隔0.2。两个阶段在基线在线动作正确时保持教师类别内最佳正例对最佳负例的 Ground 裕量，以及 Decision 类别裕量。门控阶段在基线错而冻结的未门控源策略正确时额外重复 Ground+Decision 损失。

门控稀疏项对所有门控训练决策施加，等于 `0.01 * mean(abs(tanh(score) * reconstruction_quality * content_active))`；它不是 logit 偏差。见 `code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py` 的4410–4507、4678–4692行。源代码路径均相对于 `publication/objectnav_v187_v189_v191_cpl_20260901/`。

## 指标

- 导航距离：`code/scripts/run_mtu3d_objectnav_ab.py` 239–259行与796–813行，使用官方目标 view_points 的 MultiGoalShortestPath；若数据没有视点，代码有目标position回退。长度累计每次基元动作的三维欧氏位移，包括初始扫描（925、1602行）。
- SoftSPL：`code/nav3r/navigation/mtu3d_objectnav.py` 213–220行，为软成功项乘以路径效率，分母有1e-8数值保护。
- Raw 重建：`eval/mv_recon/criterion.py` 238–282、474–548行按序列联合GT有效点求中位深度偏移与中位径向尺度；预测尺度裁剪到[1e-3,1e3]，预测乘以参考/预测尺度比。`nav3r/eval/in_domain.py` 875–992行恢复参考深度偏移、采用共同第一相机变换与中央224×224有效区域，raw最近邻结果在ICP前计算。它不是逐帧最小二乘拟合。
- 机制面板：历史审计使用不要求STOP的端点指标。2026-09-08补充报告已从原始记录按 `stop_called AND final_dtg_m <= 0.25` 重算；当前图4使用 StopSR/StopSPL，PTv3-zero改为36.36%和8.72%。其他9组及全部SoftSPL/DTG均值不变；320及983表格保持原数值。新报告核验660条显式STOP布尔值均与动作轨迹一致，本次论文更新使用本地已审计摘要。
- 当前机制点估计及正文区间统一为按回合加权的配对场景聚类估计，100,000次，seed=2026090801。坐标StopSR差12.12 pp的匹配CI为[4.35,20.63]，PTv3-zero的StopSR差10.61 pp、StopSPL差3.39 pp；错误场景复本先在同一回合内求均值。场景等权敏感性结果保存在 [新统计JSON](audit/stop025_update_20260908/analysis_stop025.json)；[旧端点审计](audit/mechanism_provenance/README.md)只作历史溯源。
