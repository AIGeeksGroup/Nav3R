# E0：STOP-aware 0.25 m 指标与推理时延复算报告

## 1. 结论

在 V191 预先冻结的 320 个未见 ObjectNav episode 上，正确 ZPlusM 点云组相对 MTU3D baseline 的优势在要求代理显式调用 STOP 后仍然成立：

- StopSR@0.25：51.875% vs 41.5625%，提升 **+10.3125 个百分点**；
- StopSPL@0.25：12.3319% vs 9.0258%，提升 **+3.3061 个百分点**；
- 场景等权 StopSR@0.25 提升 +10.2763 个百分点，14 场景聚类 bootstrap 95% CI 为 **[+4.9689, +15.9699] 个百分点**；
- 逐 episode 配对为 54 个 rescue、21 个 harm，其余持平。

因此，V191 既有的 0.25 m 在线优势不能用“代理接近目标但没有 STOP”解释。与此同时，正确点云链路明显增加了端到端运行时间，因此本实验只支持性能增益，不支持实时性主张。

## 2. 数据与冻结条件

- 数据源：远程 `runtime/objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824`；
- 固定选择：320 个 episode、14 个 HM3D 场景；
- 三个组：`baseline`、`correct`、`raw_rgbd`，每组严格 320 条且 identity 集合完全一致；
- 未重新运行导航，不改变轨迹，不重新选择样本；
- 指标从不可变 `records_*.jsonl` 中复算；
- 原始归档公式与本次复算逐项完全一致。

复算代码：`code/analyze_stop_latency_e0.py`，SHA256：

`33f38c862164796eff832ad4f312e63f5a371833d267289fbc98f57d4108636d`

在 V182/V187/V189/V191 修订包完成远程真实性复现并发布后，又从同一批远程原始 JSONL 独立重跑了一次 E0。第二次运行仍通过“每组恰好 320 条、identity 与冻结 selection 完全一致、14 个场景、历史指标公式逐项一致”四项门控；生成的逐 episode CSV 与首次运行 SHA256 完全相同（`2cf6ef65...296c5`）。两份 JSON 唯一差异是等内容 selection 文件所在的绝对路径，其 selection SHA256 均为 `113b9f4d...dd057`，所有指标、bootstrap 区间、门控和原始文件哈希均一致。复核登记见 `results/e0_stop_latency/e0_rerun_verification_20260831.json`。

## 3. 指标定义

- `SR@0.10`：最终距离不超过 0.10 m，且已调用 STOP；
- `SPL@0.10`：与上述严格成功定义一致的 SPL；
- `Prox@0.25`：最终距离不超过 0.25 m，不要求 STOP；
- `ProxSPL@0.25`：以 `Prox@0.25` 为成功条件的 SPL；
- `StopSR@0.25`：最终距离不超过 0.25 m，且已调用 STOP；
- `StopSPL@0.25`：以 `StopSR@0.25` 为成功条件的 SPL。

`Prox@0.25` 用于与既有 MTU3D/历史报告口径对照；`StopSR@0.25` 是本次补充的更严格主指标。

## 4. 三组完整结果

| 组别 | SR@0.10 | SPL@0.10 | Prox@0.25 | ProxSPL@0.25 | StopSR@0.25 | StopSPL@0.25 | SoftSPL | 最终 DTG (m) | STOP 率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MTU3D baseline | 20.0000% | 4.4746% | 41.8750% | 9.0356% | 41.5625% | 9.0258% | 14.5517% | 3.1136 | 90.0000% |
| ZPlusM correct | **22.5000%** | **5.2226%** | **52.5000%** | **12.3804%** | **51.8750%** | **12.3319%** | **16.4360%** | **2.7692** | 90.0000% |
| raw RGB-D | 19.3750% | 4.5737% | 41.2500% | 8.9503% | 40.6250% | 8.9351% | 14.6790% | 3.1284 | 89.6875% |

正确点云相对 raw RGB-D：

- StopSR@0.25：+11.2500 个百分点；
- StopSPL@0.25：+3.3969 个百分点；
- 场景等权 StopSR@0.25：+11.2221 个百分点；
- 场景聚类 bootstrap 95% CI：[+5.9147, +16.8400] 个百分点；
- 逐 episode 配对：57 rescue、21 harm。

## 5. STOP 行为排查

| 组别 | 曾进入 0.25 m 但未 STOP | 最终位于 0.25 m 内但未 STOP |
|---|---:|---:|
| baseline | 8 | 1 |
| correct | 8 | 2 |
| raw RGB-D | 10 | 2 |

三个组的 STOP 率均约 90%，且 correct 与 baseline “曾进入 0.25 m 但未 STOP”的 episode 数相同。`Prox@0.25` 与 `StopSR@0.25` 的组间增益也近似一致（+10.6250 vs +10.3125 个百分点）。这说明主要增益来自轨迹更容易抵达目标邻域，而不是通过放宽 STOP 逻辑获得。

## 6. 时延统计

| 组别 | episode 运行时 P50 / P95 (s) | worker 决策 P50 / P95 (s) | 决策往返 P50 / P95 (s) |
|---|---:|---:|---:|
| baseline | 41.97 / 141.56 | 1.8587 / 7.3105 | 2.2510 / 7.8983 |
| correct | 241.63 / 715.54 | 2.5367 / 7.3601 | 2.9174 / 7.8051 |
| raw RGB-D | 217.07 / 626.11 | 2.6145 / 9.2996 | 2.9969 / 9.6781 |

correct 组进一步分解：

- 初始扫描后首次决策（320 次）：worker P50/P95 = 2.3747/3.3665 s，往返 P50/P95 = 2.9171/3.9064 s；
- 后续重建/提交决策（3062 次）：worker P50/P95 = 2.5580/9.5231 s，往返 P50/P95 = 2.9174/9.8933 s。

端到端 episode 时间的增加不完全由单次 worker forward 解释，还包含持续 ZPlusM/Stream3R 状态维护、提交调度、I/O 和不同轨迹长度。E3 将用独立的 GPU 显存与进程峰值采样补齐资源开销。

## 7. 证据边界

本实验可支持：

1. V191 正确点云组在严格 STOP-aware 0.25 m 口径下显著优于 baseline；
2. 优势在正确点云与 raw RGB-D 的对比中同样成立；
3. 在线收益不是“不调用 STOP”的评估漏洞。

本实验不能单独支持：

1. 实时运行；
2. V183 机制或更新频率的独立因果贡献；
3. 更大场景总体的外推结论。

后两类因果问题分别由 E1（去除 V183）和 E2（每帧更新）补做实验回答。

## 8. 可复核文件

- `results/e0_stop_latency/e0_stop_latency_analysis.json`：完整逐组、逐对比、bootstrap、时延和门控结果；
- `results/e0_stop_latency/e0_stop_latency_analysis_rerun_after_recovery_20260831.json`：修订包发布后的独立远程复跑；
- `results/e0_stop_latency/e0_rerun_verification_20260831.json`：两次运行的语义等价与哈希核验；
- `results/e0_stop_latency/e0_stop_latency_summary.csv`：逐 episode 配对表；
- `configs/preregistration_e0_stop_latency_20260831.json`：E0 预注册；
- `code/analyze_stop_latency_e0.py`：确定性复算脚本。
