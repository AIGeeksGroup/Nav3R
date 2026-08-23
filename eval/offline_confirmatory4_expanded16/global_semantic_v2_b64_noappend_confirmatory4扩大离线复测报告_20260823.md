# Nav3R `global_semantic_v2_b64_noappend_confirmatory4` 扩大离线复测报告

> 日期：2026-08-23  
> 当前状态：**正式 r2 已完成并通过预注册门槛**；formal r1 为无指标的基础设施失败，单独保留。

## 1. 实验目的

本实验不是重新训练或筛选一个更好的模型，而是冻结旧离线最佳版本
`global_semantic_v2_b64_noappend_confirmatory4` 的三个既有 adapter，在更大且场景独立的
HM3D 离线理解面板上复测其增益是否稳定。

该版本在原第四组确认集上的三种子均值为：

| 指标 | 冻结 MTU3D | 点云融合版 | 绝对变化 |
|---|---:|---:|---:|
| Ground accuracy | 35.3125% | 39.8958% | **+4.5833pp** |
| Joint accuracy | 33.1250% | 34.2708% | **+1.1458pp** |
| Mean loss | 0.836673 | 0.761728 | **-0.074945** |

原结果只有 5 个场景、每种子 320 条决策，因此本轮重点增加场景数和配对决策数，而不改变模型、权重或门槛。

## 2. 版本与融合结构

### 2.1 模型身份

本轮直接复测旧 H800 `confirmatory4` 权重本身，不使用 v179 中结构相同但针对
`official_world` 坐标修正后重新训练的 `official_ovon_world_v10` 权重。

| 组件 | 种子/版本 | SHA256 |
|---|---|---|
| adapter | seed42 | `5e1f360483acff9b43d4e42ab28faea5b133c4965acc42646912312e101c713b` |
| adapter | seed123 | `1cc590fc4280a81b265ddada7831a89f29a72233b849d3a03906a0189110a94e` |
| adapter | seed777 | `5c620c3e4722b148f474642a71b7c04f7e0d9de415acc436f6f1f91f8eb89de3` |
| MTU3D Stage-2 | frozen | `0bd24d081257ecba1b58df4203ecaa657763a6c2928e59fb3a0efe8aef3fc791` |
| Sonata/PTv3 | frozen | `c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50` |

### 2.2 点云如何接入 MTU3D

1. ZPlusM/Stream3R 重建包经过固定参考相机与 Sim(3) 对齐；
2. 冻结 Sonata/PTv3 编码点云，确定性保留 256 个点云 token；
3. 使用宽度为 64 的显式全局场景语义 adapter，以 MTU3D 的指令条件化查询对点云语义做交叉注意力；
4. adapter 只产生 grounding residual；不把点 token 追加进 MTU3D memory，且不修改 decision logits；
5. 冻结 MTU3D、冻结 PTv3，只加载训练完成的 adapter 和训练集独立校准参数；本轮 `steps=0`，不发生任何训练。

这个结构能证明“点云语义信号影响离线目标理解/候选 grounding”，但不能仅凭该实验声称闭环导航 SR/SPL 改善。

## 3. 扩大数据面板

### 3.1 规模

- 16 个独立 HM3D 场景；
- 每场景预注册 64 条平衡 object/frontier 决策；
- 预计每种子 1024 条决策，三种子共 3072 条 full-point 评估；
- 另用 seed42 做 1024 条 `no_point_signal` 精确基线回退审计。

相较原确认集：场景数从 5 增至 16（3.2 倍），每种子决策从 320 增至 1024（3.2 倍）。

### 3.2 场景独立性

16 个扩大场景与原 adapter 的 17 个训练场景无交集，也与原 5 个 confirmatory4 场景无交集：

`7MXmsvcQjpJ, a8BtkwhxdRV, BAbdmeyTvMZ, bxsVRursffK, Dd4bFSTQ8gi, GLAQ4DNUx5U, LT9Jq6dN3Ea, mv2HUxq3B53, Nfvxx8J5NCo, q3zU7Yy5E5s, svBbv1Pavdk, VBzV5z6i1WS, XB4GS9ShBRE, y9hTuugGdiq, ziup5kvtCCR, zt1RVoi7PcG`。

需要特别说明：扩大集使用另一批通过 `fixed_reference` 与 alignment 审计的 geometry-path 重建包。因此它同时检验新场景泛化和一定程度的重建包域泛化；若增益衰减，不能直接归因为模型无效，必须拆分场景差异、重建域差异和接口实现。

## 4. 预注册协议

- 完整协议文件：`preregistration.json`；
- 在读取扩大面板正式指标前锁定场景、样本数、三份权重 SHA、源码 SHA、主指标和门槛；
- 三个 full-point 条件分别使用 seed42/123/777 原权重；
- no-point 条件使用 seed42 原权重，但在 PTv3 cache 后施加 `no_point_signal`；
- 主指标：Ground、Joint、Ground Top-5、Mean loss；
- 同一 `scene/episode/sub_episode/time_step` 做逐样本配对；
- 以场景为 cluster 做 10,000 次 bootstrap 95% CI；CI 如实报告，不设为硬门槛；
- 接受条件：完整性全部通过、三种子平均 Ground 增益大于 0、至少 2/3 种子 Ground 为正、平均 Joint 增益大于 0、no-point Ground/Joint 和逐样本预测严格回到基线。

## 5. 完整性与链路审计

正式启动前已确认：

- 四个关键源码 SHA 与旧确认实验一致；
- 三份 adapter SHA 与已发布权重一致；
- MTU3D 与 Sonata/PTv3 checkpoint SHA 一致；
- 所有 payload 由旧机直接经内存中继到 H100，不落本机；
- 评估在独立 staging 中运行，不覆盖当前主代码；
- GPU4/5/6 分别运行三个 full-point 种子，GPU7 运行 no-point；
- 导航主干与 PTv3 必须在结果文件中报告位级不变。

此外，正式运行使用 `steps=0` 并从冻结 adapter 读取既有校准参数。旧 17 个训练场景在这一模式下不会参与任何计算或统计；为避免四个进程重复构建完全无用的训练场景 PTv3 cache，评估专用 manifest 将 `selected_train_scene_ids` 置空，同时在 `source_adapter_train_scene_ids` 中原样保留 17 个训练场景身份。这个纯调度优化不修改源码、权重、校准、验证样本或 forward，已先在 2-decision 烟测中验证。

## 6. 扩大复测结果

### 6.1 三种子主结果

冻结 MTU3D 基线在三个种子中逐位相同。所有精度均基于每种子 1024 条、16 个场景的同一配对面板。

| seed | Ground 基线 | Ground 融合 | ΔGround | Joint 基线 | Joint 融合 | ΔJoint | Top-5 基线 | Top-5 融合 | ΔTop-5 | Mean loss 变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 45.2148% | 45.4102% | **+0.1953pp** | 40.4297% | 40.9180% | **+0.4883pp** | 82.2266% | 83.3984% | **+1.1719pp** | -0.052252 |
| 123 | 45.2148% | 45.6055% | **+0.3906pp** | 40.4297% | 40.3320% | -0.0977pp | 82.2266% | 84.6680% | **+2.4414pp** | -0.052594 |
| 777 | 45.2148% | 46.1914% | **+0.9766pp** | 40.4297% | 41.4062% | **+0.9766pp** | 82.2266% | 83.6914% | **+1.4648pp** | -0.052270 |
| **三种子均值** | **45.2148%** | **45.7357%** | **+0.5208pp** | **40.4297%** | **40.8854%** | **+0.4557pp** | **82.2266%** | **83.9193%** | **+1.6927pp** | **-0.052372** |

直接结论：

- Ground 为 **3/3 种子正增益**；
- Joint 为 2/3 种子正增益，三种子均值仍为正；
- Ground Top-5 为 **3/3 种子正增益**，而且增益比 Top-1 更稳定；
- 3072 个种子×决策配对中，Ground rescue/harm 为 `81/65`，净救回 16；Joint 为 `59/45`，净救回 14。

### 6.2 场景聚类 bootstrap

以场景为统计 cluster、固定三个冻结种子为模型副本，10,000 次 bootstrap：

| 指标 | 三种子均值增益 | 场景 cluster 95% CI |
|---|---:|---:|
| Ground Top-1 | +0.5208pp | [-0.7161pp, +1.6927pp] |
| Joint | +0.4557pp | [-0.4557pp, +1.3346pp] |
| Ground Top-5 | **+1.6927pp** | **[+0.7161pp, +3.0599pp]** |

因此应区分两种强度的证据：

1. Top-1 Ground/Joint 的点估计和种子方向支持“小幅改善”，但 16 场景 cluster CI 仍跨 0，不能写成统计上已经排除零效应；
2. Top-5 的三种子方向一致，且合并场景 CI 下界大于 0，是本轮扩大面板中更稳健的证据，说明点云主要改善了候选排序/召回，但把正确候选推到 Top-1 的能力仍有限。

### 6.3 逐场景异质性

| 场景 | ΔGround | ΔJoint | ΔTop-5 |
|---|---:|---:|---:|
| y9hTuugGdiq | +5.21pp | +3.12pp | +10.42pp |
| 7MXmsvcQjpJ | +4.17pp | +1.56pp | +2.60pp |
| zt1RVoi7PcG | +2.60pp | +3.12pp | 0.00pp |
| q3zU7Yy5E5s | +2.08pp | +1.04pp | +1.04pp |
| ziup5kvtCCR | +2.08pp | +2.08pp | +0.52pp |
| BAbdmeyTvMZ | +1.56pp | 0.00pp | +1.56pp |
| LT9Jq6dN3Ea | +1.56pp | +1.04pp | 0.00pp |
| XB4GS9ShBRE | +0.52pp | +2.08pp | +2.08pp |
| a8BtkwhxdRV | +0.52pp | +1.56pp | +1.56pp |
| svBbv1Pavdk | +0.52pp | 0.00pp | +1.56pp |
| bxsVRursffK | 0.00pp | -1.04pp | +2.08pp |
| Dd4bFSTQ8gi | -1.56pp | 0.00pp | +2.08pp |
| VBzV5z6i1WS | -1.56pp | 0.00pp | +2.60pp |
| GLAQ4DNUx5U | -2.08pp | -3.12pp | -0.52pp |
| Nfvxx8J5NCo | -3.65pp | -1.56pp | +0.52pp |
| mv2HUxq3B53 | -3.65pp | -2.60pp | -1.04pp |

10/16 场景的 Ground 点估计非负，6/16 为负。效应明显依赖场景，这解释了扩大后 Top-1 从原来的 +4.58pp 缩小到 +0.52pp，也说明后续不能继续只靠全局语义单残差：需要候选局部几何、重建质量和保守置信门控来避免在不适合的场景中产生 harm。

### 6.4 no-point 与 loss 归因

seed42 的 `no_point_signal` 在 1024 条决策上：

- Ground、Joint、Top-5、Decision 均与冻结 MTU3D 基线完全相同；
- 每条样本的 ground/decision argmax 预测也完全相同；
- 证明 full-point 条件中的离散预测变化确实来自点云支路，而不是重新训练 MTU3D。

但 no-point 的 mean loss 从 0.684242 降到 0.633684，原因是加载 adapter 时也加载了训练集独立拟合、保持 argmax 的温度/偏置校准。loss 必须拆分：

| 分量 | loss reduction |
|---|---:|
| 基线 → no-point（校准/非点云项） | 0.050558 |
| no-point → full-point seed42（点云特异增量） | **0.001694** |
| 基线 → full-point seed42（总变化） | 0.052252 |

所以不能把总 `-0.05237` 全部写成点云贡献；点云特异的连续 loss 证据以 seed42 的 `0.001694` 为准。离散 Ground/Top-5 改变不受这一 argmax-preserving 校准混淆。

### 6.5 无指标的 formal r1 基础设施失败

formal r1 在生成任何性能指标前统一退出。原因是评估专用 manifest 已正确省略训练场景，但启动参数错误保留了训练期 `selection_decisions_per_scene=32`，使旧脚本尝试对空的训练 selection panel 聚合，报 `Cannot finalize empty validation metrics`。该错误发生在验证 forward 和结果落盘前，不能解释为模型或数据表现。

r2 只把 `steps=0` 时不应启用的 selection/calibration 计数改为 0；模型、三份权重、16 个场景、每场景 64 条决策、源码、forward、指标和门槛全部不变。修订已在正式 r2 前写入 `preregistration_amendment_r1.json`，r1 日志保留且不纳入性能统计。

## 7. 结论边界

本轮扩大复测为旧 `global_semantic_v2_b64_noappend_confirmatory4` 增加了比原确认集大 3.2 倍、场景完全独立的离线证据。结果支持以下结论：

1. 冻结 ZPlusM 点云经冻结 PTv3 接入冻结 MTU3D 后，在新场景上的 Ground Top-1 和 Joint 有小幅正点估计；Ground 为 3/3 种子正增益；
2. 更稳健的证据是 Ground Top-5：三种子均正、合并场景 cluster CI 下界大于 0，说明点云能够改善理解阶段的候选召回与排序；
3. Top-1 增益存在明显场景异质性，合并 CI 仍跨 0；旧全局语义 adapter 能证明信号有效，但不是最终在线融合方案；
4. no-point 的逐预测精确回退排除了“只是又训练了 MTU3D 参数”的解释；MTU3D 和 PTv3 在四组结果中均位级不变；
5. 本实验只支持离线理解结论，不能把 Ground/Joint 写成 ObjectNav 的 SR/SPL，也不能把 v179 在线权重误写成旧 confirmatory4 权重。

对下一版 v182 的直接启示是：保留已证明有效的 PTv3 语义来源，但应把候选局部 token 更早接入 MTU3D layer3→layer4，并用独立重建质量/候选置信门抑制 6 个负增益场景，而不是继续放大全局 residual 或只调最终分数。

## 8. 结果文件索引

- `formal_r2/analysis.json`：预注册聚合、三种子/场景 bootstrap、rescue-harm、no-point loss 拆分；
- `formal_r2/seed{42,123,777}/result.json`：三种子完整 1024 条逐样本结果；
- `formal_r2/no_point_seed42/result.json`：no-point 逐样本对照；
- `payload_sha_audit.json`：旧机/H100 146 个 payload 文件 SHA256 逐项一致；
- `transfer_audit.json`：不落本机的跨机传输记录；
- `preregistration.json` 与 `preregistration_amendment_r1.json`：原预注册及 r1 无指标基础设施修订。

