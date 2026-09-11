# E2 `every_observation` 完整重跑结果报告

日期：2026-09-01  
实验性质：v187 `defer_commit_until_translation` 的单变量 commit-schedule 消融  
正式结果目录：`results/e2_every_observation_formal_disjoint_pairs_r2`

## 1. 结论先行

E2 第二轮已按原预注册协议从 selection index 0 开始完整重跑，并通过全部完整性门：**66/66 条轨迹、66/66 个视频、14 个场景、身份严格匹配、链路审计通过、指标公式逐条重算通过**。第一轮 r1 的 48/66 不完整记录没有被复用、拼接或用于调参。

结果是一个有效的近零/轻微负向消融：把 v187 的 `defer_commit_until_translation` 改为 `every_observation` 后，StopSR、StopSPL、Prox、ProxSPL 和 SR/SPL@0.10 在 66 个配对 episode 上全部不变；SoftSPL 下降 `0.000323`，最终 DTG 平均恶化 `0.0251 m`。处理组新增了 **5,786 次纯转向地图提交**，地图提交总数从 6,796 增至 12,578（`+85.08%`），但没有换来任何二值导航收益。

因此，E2 不支持“每个观测都提交地图会改善导航”；它支持保留当前 translation-gated commit：在这个冻结面板上，后者以更少的地图提交取得相同二值成功率，并在连续进度指标上略好。该结论只针对“地图何时暴露给 PTv3”的 schedule，不能写成移除了质量门、异常回滚或整个 transaction。

## 2. r1 失败与本次 r2 的关系

r1 在 48/66 后因 selection index 43 首次决策前没有合格点缓存而 fail-closed。该不完整运行继续作为失败证据保留，性能解释仍被禁止。随后对同一 identity 的隔离双 schedule 复现证明两组都能完成 11/11 次初始更新并进入首动作，说明故障不是该样本或 `every_observation` 的确定性必现错误。

r2 在结果产生前冻结了 clean-rerun amendment：

- 不复用 r1 的 48 条记录；
- 原 66 个 identity、14 个场景、顺序和 selection SHA 不变；
- 模型、adapter、task adapter、质量门、v183、500 步预算、12 步初始扫描和指标阈值不变；
- 唯一方法变量仍是 `defer_commit_until_translation → every_observation`；
- 只把输出目录改为 r2，并采用 GPU5/4、GPU7/6 两组互斥 worker/renderer 配对；
- 无论结果方向如何都报告。

r2 于 `2026-09-01T03:24:58Z` 启动，`06:57:25Z` 完成，墙钟时间约 **3 小时 32 分**。上一轮故障索引 43 在 r2 中正常完成，没有放宽质量门或加入样本补丁。

## 3. 固定实验协议

| 项目 | 固定值 |
|---|---|
| selection | v187 identity-fresh66，66 episodes / 14 scenes |
| selection SHA256 | `54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b` |
| control | immutable v187 correct，`defer_commit_until_translation` |
| treatment | 同一链路，`every_observation` |
| v182 seed123 adapter | `39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b` |
| ObjectNav task adapter | `ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45` |
| 点云融合 | v182 candidate-local layer3→layer4 quality-gated PTv3 memory |
| 安全仲裁 | v183 active-class-safe，保持开启 |
| 初始扫描 | 12 步、无目标信息、计入步数 |
| 最大步数 | 500 |
| 低层控制 | Habitat GreedyGeodesicFollower |
| 目标坐标 | 不传给策略，也不传给低层控制 |
| bootstrap | 14-scene equal-weight，100,000 次 |
| GPU | worker GPU5/7；Habitat renderer GPU4/6 |

## 4. 完整性与链路验收

| 检查 | 结果 |
|---|---:|
| 轨迹记录 | 66/66 |
| 视频 | 66/66 |
| 场景 | 14 |
| identity 集合与 selection 完全一致 | 通过 |
| single-variable contract | 通过 |
| adapter/task-adapter SHA | 通过 |
| 冻结公式重算 | treatment/control 各 66 条，0 mismatch |
| 目标坐标传给策略 | 否 |
| 目标坐标传给低层控制 | 否 |
| 链路审计 | passed |
| 视频分辨率、帧数、非空、非冻结 | 全部 passed |
| 远程逐文件 inventory | passed；100 files，524,344,498 bytes，0 symlink |

这里 `analysis.status=passed` 表示真实性和完整性通过，不表示 treatment 性能优于 control。

## 5. 导航结果

| 指标 | immutable v187 correct | every-observation r2 | r2 − control |
|---|---:|---:|---:|
| StopSR@0.10 | 19.6970% | 19.6970% | 0.0000 pp |
| StopSPL@0.10 | 0.039927 | 0.039927 | 0 |
| Prox@0.25 | 60.6061% | 60.6061% | 0.0000 pp |
| ProxSPL@0.25 | 0.157803 | 0.157803 | 0 |
| StopSR@0.25，严格 `<0.25` | 60.6061% | 60.6061% | 0.0000 pp |
| StopSPL@0.25，严格 `<0.25` | 0.157803 | 0.157803 | 0 |
| StopSR@0.25，MTU3D `<=0.25` | 60.6061% | 60.6061% | 0.0000 pp |
| SoftSPL | 0.180989 | 0.180666 | **−0.000323** |
| 最终 DTG | 2.37937 m | 2.40448 m | **恶化 0.02510 m** |
| STOP 调用率 | 93.9394% | 93.9394% | 0.0000 pp |

所有二值指标的 14-scene equal-weight 差值与 95% CI 均为 `[0,0]`。SoftSPL 的 scene-equal 差值为 `−0.000305`，95% CI `[-0.000915,0]`；DTG benefit（正数代表 treatment 更近）为 `−0.02367 m`，95% CI `[-0.07101,0]`。

逐 episode 方向统计：

- 所有 SR/SPL/Prox 指标：0 rescue、0 harm、66 tie；
- SoftSPL 与最终 DTG：0 rescue、1 harm、65 tie。

## 6. 配对行为审计

新增的只读审计从 `analysis.json` 已冻结的 treatment/control raw JSONL 路径读取 action trace，并先验证每个文件 SHA：

| 行为检查 | 结果 |
|---|---:|
| primitive action trace 完全相同 | 65/66（98.48%） |
| 高层 decision signature 完全相同 | 59/66（89.39%） |
| 全部报告标量指标逐位相同 | 65/66（98.48%） |

7 个 episode 的高层目标签名发生变化，但其中 6 个最终产生完全相同的 primitive action trace 和指标。唯一真正改变动作序列的 identity 为：

```text
c72307a640b24f655bf7d6b38268874bb1d4eb652ff8951ed7c2494b4e2962e3
scene=p53SfW6mjZe, episode=2, object=tv_monitor
```

它从 primitive step 107 开始分叉，两组都跑满 500 步且二值结果仍为失败；`every_observation` 的 SoftSPL 低 `0.021342`，最终 DTG 多 `1.65686 m`。这一个 episode 完全解释了整体连续指标的轻微退化。

高层 signature 的 1e-5 m 舍入比较比 primitive action 更敏感；“7 个高层差异”不能写成 7 条不同轨迹。实际闭环动作差异是 1/66。

## 7. Schedule 机制是否真的改变

| 机制计数 | control | every-observation | 差值 |
|---|---:|---:|---:|
| navigation actions | 12,644 | 12,644 | 0 |
| reconstruction/update requests | 12,578 | 12,578 | 0 |
| map commits | 6,796 | 12,578 | **+5,782（+85.08%）** |
| rotation-only commits | 0 | 5,786 | **+5,786** |
| high-level decisions | 1,082 | 1,085 | +3 |
| v183 接受点分支 | 696 | 704 | +8 |
| v183 拒绝点分支 | 386 | 381 | −5 |
| v183 点分支类别变化 | 205 | 200 | −5 |

这说明实验变量真实生效：treatment 几乎把每次更新都暴露为地图提交，并在纯转向观测上产生 5,786 次提交。结果近似不变不是 flag 没接上，而是这些额外地图状态极少改变最终低层动作；v183 的保守仲裁又吸收了部分高层差异。

## 8. ZPlusM 重建质量与稳定性

完整 r2 共记录：

- 12,526 次有效更新尝试；
- 11,182 次接受，整体接受率 **89.27%**；
- initial scan 接受率 86.17%，navigation 接受率 89.46%；
- 平移观测接受率 91.60%，纯转向/小转动观测接受率 86.56%；
- accepted median depth error 的 episode 中位数为 0.01462 m；
- accepted p90 depth error 的 episode 中位数为 0.04313 m；
- trusted voxels 中位数 78,970.5，最小值 138，仍高于 128 的硬门槛；
- 拒绝原因：metric residual gate 1,338 次、scale match 不足 4 次、trusted voxels 不足 2 次。

r2 没有出现 CUDA OOM、worker exception 或“首决策前无合格缓存”。这说明 r1 的故障没有在干净资源窗口下复现，但单次成功重跑不足以在三类运行时候选原因之间给出唯一因果归因。

## 9. 为什么 every-observation 没有带来收益

结合机制与行为审计，最直接的解释是：

1. 两种 schedule 的重建请求数相同，差别主要发生在纯转向观测是否立刻把新地图暴露给 PTv3；
2. 纯转向带来的新几何信息和视角基线有限，其接受率也低于平移观测；
3. v182 adapter 的点云残差相对冻结 MTU3D 很保守，v183 又拒绝风险类别切换；
4. 所以 5,786 次额外提交只在少量高层 waypoint 上留下可测差异，最终只有 1 条 primitive action trace 分叉；
5. 额外提交没有改善成功率，反而在该分叉 episode 上造成轻微连续进度损失。

这不是“点云对导航没有帮助”的实验。control 与 treatment 都使用同一个 v182 点云融合模型；E2 只比较同一模型的两种地图提交时机。点云相对 MTU3D baseline 的主证据仍来自 v187/v189/v191/E0。

## 10. 论文可用表述

推荐：

> On the frozen 66-episode panel, replacing translation-gated map commits with commits at every observation increased map commits from 6,796 to 12,578, including 5,786 rotation-only commits, but changed only one primitive action trajectory and produced no gain in Success or SPL. We therefore retain translation-gated commits as the more efficient and slightly safer schedule.

必须避免：

- “移除了整个 transaction”；
- “every-observation 显著更差”；二值指标完全持平，连续退化仅由 1 条轨迹贡献；
- “E2 证明点云无效”；两组都有点云；
- 使用 r1 的 48 条部分轨迹补充或强化 r2 数值。

## 11. 复现入口

- 主分析：`results/e2_every_observation_formal_disjoint_pairs_r2/analysis.json`
- 指标表：`results/e2_every_observation_formal_disjoint_pairs_r2/summary.csv`
- 配对动作审计：`results/e2_every_observation_formal_disjoint_pairs_r2/action_divergence_audit.json`
- 链路审计：`results/e2_every_observation_formal_disjoint_pairs_r2/treatment_chain_audit.json`
- 视频审计：`results/e2_every_observation_formal_disjoint_pairs_r2/treatment_video_audit.json`
- ZPlusM 汇总：`results/e2_every_observation_formal_disjoint_pairs_r2/treatment_zplusm_summary.json`
- clean-rerun amendment：`results/e2_every_observation_formal_disjoint_pairs_r2/preregistration_clean_rerun_amendment.json`
- 原始远程资产 inventory：`remote_assets/e2_every_observation_formal_disjoint_pairs_r2_inventory.json`
- 配对动作审计代码：`code/analyze_e2_action_divergence.py`
- r1 历史失败审计：`reports/E2_EVERY_OBSERVATION_FORMAL_FAILURE_AUDIT_20260831.md`

远程原始轨迹和 66 个视频保留在：

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/
physbench_nav3r_objectnav_20260814/runtime/publication/
icra2027_v011_new_experiments_20260831/results/
e2_every_observation_formal_disjoint_pairs_r2/
```
