# Nav3R：ZPlusM 重建点云经 PTv3 融合到 MTU3D 的完整实验总结

日期：2026-08-22  
覆盖范围：2026-08-04 至 2026-08-22 已完成的离线理解、在线 ObjectNav、因果对照与接口审计  
当前状态：v179 已完成 66 episode 大样本复测；v181 仍在进行 66 episode、24 场景、含 PTv3 前坐标破坏的扩大复测  

## 1. 报告目的与结论摘要

本项目的核心研究问题是：

> 在不读取目标真实坐标、不用目标 Oracle 最短路径、保持 ZPlusM、Sonata/PTv3 与 MTU3D 原主干冻结的条件下，实时 ZPlusM 累计重建点云经过冻结 PTv3 编码后，能否为 MTU3D 的目标理解、候选选择和真实闭环导航提供稳定增益？

截至 2026-08-22，最准确的结论是：

1. **点云链路已经真实接通。** RGB-D、位姿、ZPlusM/Stream3R 累计重建、PTv3 编码、融合模块、MTU3D 高层 waypoint、Habitat `GreedyGeodesicFollower` 低层执行、STOP、指标和视频均已形成可审计闭环。PTv3-zero 能精确返回基线；正确点云、坐标破坏和错误场景会产生可测的中间表示或动作差异。
2. **离线理解层面已经有明确正证据。** 若以 Ground Accuracy 的最大增益衡量，旧版 `global_semantic_v2_b64_noappend_confirmatory4` 是当前最好版本：三种子 Ground 从 35.31% 提高到 39.90%，平均 **+4.58pp**；Joint 平均 **+1.15pp**，3/3 种子为正。
3. **现代严格 OOF 中最稳定的离线动作证据是 v166。** 在 145 个 official HM3D train 场景、5-fold×3-seed 场景隔离 OOF 上，正确点云相对冻结 MTU3D 的在线动作准确率平均 **+0.5645pp**，场景聚类 95% CI 为 **[+0.2380,+0.9052]pp**；相对坐标打乱 **+0.2948pp**，CI 为 **[+0.0825,+0.5100]pp**。
4. **当前闭环 ObjectNav 主效应最好的大样本结果是 v179。** 在 66 episode、13 场景上，三种子逐 episode 均值相对基线为：SR@0.10 **+1.01pp**、SPL@0.10 **+0.46pp**、按 MTU3D 不要求 STOP 的 SR@0.25 **+2.02pp**、SPL@0.25 **+0.77pp**、SoftSPL **+1.00pp**、最终 DTG 降低 **0.237 m**。这些点估计方向一致，但场景聚类置信区间仍跨零，且该轮尚无同批坐标打乱/错误点云对照，因此属于“目前最好在线趋势”，还不是最终充分证据。
5. **最好的闭环几何因果证据来自 v166 固定 12 场景。** 正确点云相对坐标破坏的 SR@0.10、SR@0.25 均高 **8.33pp**，SPL@0.10 高 **1.991pp**，且后者场景聚类 CI 为正；但正确点云相对基线在不同种子间方向不一致，所以不能取代 v179 作为大样本主效应结果。
6. **目前仍不能写成“已经稳定证明点云提高 ObjectNav”。** 已有离线可复现小增益、在线正向点估计和部分坐标特异性证据，但在线主效应的场景聚类区间、种子一致性和新场景泛化尚未全部满足。正在运行的 v181 正是用于补足 v179 的场景覆盖和 PTv3 前坐标因果对照。

## 2. 三种“最好结果”必须分开理解

不同版本回答的问题不同，不能只看一个百分比排序。

| 最佳口径 | 当前版本 | 核心结果 | 为什么是“最好” | 主要限制 |
|---|---|---|---|---|
| 离线 Ground 最大增益 | 旧全局语义 b64 | Ground +4.58pp；Joint +1.15pp | 增益最大，三种子均正，loss 同时改善 | 只有 5 个确认场景、320 决策；主要利用全局语义，精确坐标依赖弱 |
| 严格场景隔离 OOF 在线动作 | v166 | correct−baseline +0.5645pp；correct−coordinate +0.2948pp，两个 CI 下界均为正 | 145 场景、5-fold×3-seed、动作口径与部署一致 | 效应量小；没有达到当时预注册的 +1pp 门槛 |
| 大样本闭环 ObjectNav 主效应 | v179 | 66 episode 上两种 SR/SPL、SoftSPL、DTG 均平均正向 | 同 episode 配对、三种子、264 视频；比旧 12 条稳定 | 场景仅 13 个；CI 跨零；本轮尚无坐标/错误点云对照 |
| 闭环正确坐标因果对照 | v166 固定 12 场景 | correct−coordinate：SR@0.10/0.25 +8.33pp，SPL@0.10 +1.991pp | PTv3-zero 精确基线，坐标在 PTv3 前破坏并重编码 | 36 个 seed-episode，种子异质性大，correct−baseline 非全面正向 |

因此，本报告把旧 b64 称为“离线 Ground 最好”，把 v166 称为“严格 OOF 因果稳定性最好”，把 v179 称为“当前在线大样本主效应最好”。三者并不矛盾。

## 3. 从实时重建到导航的完整闭环

### 3.1 公平的在线观测起点

基线与拼接版使用相同的 HM3D ObjectNav episode、起始位姿、目标类别、RGB-D、相机参数、动作预算和低层导航器。当前 MTU3D 对齐协议在每次高层决策前执行完整 360° 无目标信息扫描：

- 12 次 30° 原地旋转；
- 扫描动作计入总步数并写入视频；
- 扫描阶段不调用目标坐标或导航 Oracle；
- 上一段 follower 行进观测最多均匀采样 6 帧，与当前 12 帧扫描共同形成 MTU3D 多视角输入；
- 基线也执行完全相同的扫描，只是不启用点云融合分支。

早期协议曾用单帧开始决策，出现仅 68 个可信体素；随后改为 12×30°、24×15°多视角扫描并修复累计与质量门。当前正式 GGF 链路已经不再从单帧、稀疏点云直接决策。

### 3.2 ZPlusM/Stream3R 实时累计重建

拼接版在每个 primitive action 后接收当前 RGB、Depth、相机内参和位姿。重建链路可概括为：

```text
连续 RGB-D + 相机位姿
        │
        ├── 相邻/局部多视角窗口建立当前重建增量
        ├── Habitat Depth 用于米制尺度、深度一致性和质量审计
        ├── 坐标变换到统一世界参考系
        ├── 置信度与几何一致性筛选
        ├── 体素化、去重与累计融合
        └── 接受本次增量；若质量不合格则原子拒绝并保留上一份有效地图
```

这里的“累计点云”不是一次性离线完整场景，也不是所有帧简单叠加，而是截至当前动作时刻、只由已经观察到的 RGB-D 和位姿构成的持续地图：

- 初始扫描提供第一批多视角重叠，形成首份有效点云；
- 行进中新的局部窗口继续补充未见区域；
- 不合格更新不会降低门槛补点，也不会静默切换成无点基线；
- 当前决策只读取截至该时刻已接受的累计状态，不能读取未来帧；
- 目标真实坐标、官方 VIEW_POINTS 和 evaluator DTG 不进入重建或策略。

当前正式在线链路中，典型决策的可信体素中位数约为 7.8–8.3 万，ZPlusM 更新接受率通常约 89%–99%，具体取决于版本的重建质量门与运行协议。早期“68 个体素”表示只有 68 个体素通过完整筛选，而不是物理场景只有 68 个点；该异常已经被多视角初始化和原子质量门修复。

### 3.3 冻结 Sonata/PTv3 三维编码

通过质量门的累计点云被整理为 Sonata/PTv3 兼容输入，包含坐标、颜色和法向等通道。Sonata/PTv3 主干始终冻结，训练前后参数指纹保持不变。

PTv3 的高分辨率输出恢复为逐点/逐体素多尺度特征，特征维数为 1088。后续不同版本有两类用法：

1. **全局用法**：从全场点特征中确定性选取或池化最多 256 个 token，再做位置无关的场景语义注意力；
2. **候选局部用法**：围绕 MTU3D 的每个 object/frontier candidate，从 0–0.5 m、0.5–1.5 m、1.5–3.0 m 三个距离壳层读取最多 24/24/16 个 token，总计最多 64 个，不做整场全局平均。

正确的候选局部方案同时保留：

- PTv3 高分辨率特征；
- 与候选的相对三维位置、距离、方向和壳层；
- 与点同源的视觉/语义特征；
- ZPlusM 置信度、观测次数、新鲜度、覆盖率等质量量；
- object/frontier 候选类型；
- 目标类别或语言 prompt 条件化后的 MTU3D candidate query。

### 3.4 MTU3D 理解与候选决策

MTU3D 在本项目中承担的是高层理解与 waypoint 选择，不是直接输出 `MOVE_FORWARD/TURN/STOP` 的低层策略。其在线链路包括：

1. 从 RGB-D、多视角 memory、top-down map 和 fog-of-war 生成 object 与 frontier 候选；
2. 目标类别/语言 prompt 与候选在 Spatial Reasoning Transformer 中交互；
3. 预测本次应选择 object 还是 frontier；
4. 在相应类别内选出目标候选并输出世界坐标 waypoint；
5. object waypoint 到达后结束，frontier waypoint 到达后再次扫描和推理。

本项目中的点云曾从三个位置接入 MTU3D：

- **最终 Ground logits 前后**：全局语义残差、候选分数残差、PoE；
- **中后层**：第 3 层之后、第 4 层之前写入 candidate query；
- **较早的 SRT 内部**：第 0/1/2 层 prompt cross-attention 后、spatial self-attention 前，让点云 token 继续参加空间关系推理。

除专门说明的 LoRA/融合模块外，MTU3D 原始主干、原 ground head、decision head 和 Stage-1 均冻结。训练的通常只是点投影、相对位置、局部 cross-attention、低秩旁路、残差尺度和质量/优势门。

### 3.5 Habitat GGF 低层执行

MTU3D 输出的 waypoint 先吸附到 agent 所在 navmesh island，再交给 Habitat `GreedyGeodesicFollower` 执行。GGF：

- 只接收模型选出的 waypoint；
- 不接收目标类别、目标坐标、VIEW_POINTS 或目标最短路径；
- 负责理想化的局部到点控制；
- follower 动作、扫描动作和 STOP 均计入预算并保存视频。

因此当前实验严格回答的是：**在相同理想低层执行器下，ZPlusM→PTv3 是否改善 MTU3D 高层理解和 waypoint 选择**。它不是 Habitat Challenge 的纯传感器端到端低层控制成绩。

## 4. 公平性、指标和因果对照

### 4.1 基线与拼接版唯一差异

两组相同：episode、RGB-D、位姿、目标类别、扫描、MTU3D Stage-1/Stage-2、候选、GGF、动作预算、STOP 和 evaluator。

拼接版唯一新增：

```text
实时 RGB-D/位姿
→ ZPlusM 累计点云
→ 冻结 PTv3
→ 已训练点云融合模块
→ MTU3D 内部 query 或 Ground/Decision 分数的受控增量
```

### 4.2 指标口径

- `Ground Accuracy`：目标候选/waypoint 选择是否正确；
- `Decision Accuracy`：object/frontier 类型是否正确；
- `Joint`：类型和候选同时正确；
- `online action accuracy`：按真实部署流程，先使用冻结模型预测类别，再在实际激活类别内评价动作；
- `SR@0.10 m`：当前 Habitat ObjectNav-v2 严格成功口径，显式 STOP 且到目标 VIEW_POINTS 的 geodesic DTG≤0.10 m；
- `SR@0.25 m`：MTU3D 原在线脚本的兼容口径，不是 Habitat 官方主阈值；
- `SPL@0.10/0.25`、`SoftSPL`、最终 `DTG`、碰撞率、路径长度、步数和视频。

### 4.3 主要因果对照

- `PTv3-zero/no-point`：点云路径输出严格为零，必须逐位回到冻结基线；
- `coordinate/axis scramble`：在 PTv3 前破坏坐标并重新编码，点特征输入保持不变；
- `candidate binding shuffle`：点 token 与候选身份错配；
- `semantic shuffle/zero`：保留几何但破坏语义；
- `wrong scene`：用预先固定的另一场景点云；
- `raw RGB-D point cloud`：不使用 ZPlusM 重建，仅对原始深度反投影累计；
- `baseline`：无任何点云融合。

报告中的“正确点云高于基线”回答主效应；“正确点云高于坐标/错误场景”才支持收益依赖当前场景真实三维结构。

## 5. 历次融合方式与结果总览

下表按机制阶段归纳主要版本；纯启动脚本、资源调度和不产生模型结论的烟测版本不单独列出。

| 版本/阶段 | 点云表示与接入位置 | 可训练部分 | 主要结果 | 结论与失败归因 |
|---|---|---|---|---|
| 早期全局 token | 64/256 个 PTv3 全局 token，追加或显式全局注意力 | 投影、位置/置信偏置、门 | 单种子 Joint 曾 +2.19pp；no-point 回基线 | 能利用全局场景语义，但打乱坐标影响小；append 会改变原 mv memory 归一化，后续关闭 |
| 旧全局语义 b64 | 最多 256 全局 PTv3 token，经 64 维显式场景语义瓶颈，只给 Ground logits 加 residual；不 append，不改 decision | 全局语义 query-attention、投影、残差与校准 | Ground +4.58pp，Joint +1.15pp；当前离线 Ground 最好 | 主要是全局语义，不依赖精确局部几何；闭环有效但种子/场景不稳 |
| 全局语义+局部空间 late adapter | 256 全局 token + 1024 高分辨率 token；在 MTU3D 全部推理后改 Ground/stop-explore logits | 约 128 万参数 adapter | 三种子 Ground/Joint 均仅 +0.208pp，Decision 0pp | 接入过晚，点云不能改变 MTU3D 内部候选表征；空间坐标还暴露过世界系/相机系错接并已修复 |
| v18 Point Memory LoRA | 256 PTv3 token 作为独立 point memory，在 MTU3D 后两层添加 point CA；Q/K/V/O rank-8 LoRA | 约 95.8 万参数；MTU3D/PTv3 冻结 | Ground +1.56pp、Joint +1.88pp；但 loss 变差，wrong scene/乱坐标不差 | 工程接通但因果失败；模型把点云当全局偏置，旧诊断集 Decision 还出现单类划分缺陷 |
| v19 local-causal LoRA | 独立 Point Memory，候选只读 2 m 内点；wrong/coordinate KL 回基线 | 同类 LoRA、局部 mask、门 | seed42 Ground +0.31pp、Joint 0；object-only 无收益 | 修复了错场景伪增益，却暴露静态场景点云与逐决策标签不同步、局部覆盖不足的问题 |
| v26/候选局部高分辨率 | 高分辨率 PTv3 token、相对几何、质量、目标条件；第 3 层后第 4 层前单次插入；null-memory centering | point projector、局部 CA、FFN、门 | 训练/selection 可明显降 loss，因果控制链路通过；但旧任务基线弱、泛化不足 | 确立了“候选局部、单点插入、无全局平均”接口，尚未形成可靠在线收益 |
| v107/v142 | 候选局部 PTv3 ranker，语义和几何选择 PTv3 value；再用置信度校准 Ground residual | 冻结 ranker+小型状态自适应 gate | 离线 Ground 33.99%→36.21%；coordinate 36.36%，坐标并不更差 | 离线表面提升缺乏坐标特异性；v155 的 66 episode/24 场景在线：baseline SR@0.25 45.45%，correct 36.36% |
| v140 | PTv3 feature×相对几何显式交互，按近/中/远壳层聚合，目标条件化候选和类型打分 | 候选局部几何 ranker | correct Top1 28.88%，coordinate 24.27%，**+4.60pp**；Joint 约 +3.58pp | 当前最强几何特异性；但绝对 Top1 比 MTU3D 33.99% 低 5.11pp，只能做互补专家 |
| v152 | 候选条件化 Stage3→Stage4 共享低秩桥，含 hard negative | 低秩桥与门 | correct−baseline 约 +0.30pp Ground、+0.20pp Joint；correct≈coordinate | 信号未断，但冻结 v107 context 对坐标打乱只变化约 6.6%，远弱于 wrong-scene 75.3%，几何可分性不足 |
| v159 | 冻结 v140 的 combined/geometric candidate context 分两路写入 layer3→layer4，不做全局平均 | 两个 rank-32 query bridge | baseline 33.99%，correct 32.71%，coordinate 32.71%；correct−baseline −1.28pp | 只传中间 context，没传 v140 已验证的 final logits/geometry residual/type logits；冻结 layer4/head 无法重建非线性排序 |
| v161 | 显式 v140 Ground/type score residual；只改在线实际 active 类；decision-wrong abstain | residual bridge、保守门 | 14 折诊断 correct−baseline +0.1674pp，correct−coordinate +0.0108pp；1 折来源门失败 | 保护基线但动作改变率仅 2.74%，几何特异性在分数校准后被抵消；完整 15 折 OOF 不成立 |
| v166 | 每个 MTU3D candidate query 只 cross-attend 自己的局部 PTv3 token；key=PTv3+语义+相对几何，value=PTv3×v140 几何基；联合 Ground/type residual | v140 几何子集、局部 CA、Ground/Decision 门；主干冻结 | OOF correct−baseline +0.5645pp，correct−coordinate +0.2948pp，两个 CI 为正 | 当前现代 OOF 最好；但门几乎全开，在线动作被广泛改写，种子方差大 |
| v167 | v166 的更保守部署缩放，只改 active 候选类 | 冻结 checkpoint，固定较小幅度 | 2 场景非常强；后续 10 场景 SR@0.25 −3.33pp、SR@0.10 −26.67pp | 小样本乐观；简单缩放不能学会“何时信点云” |
| v169 selective PoE | active 类内 log-probability Product-of-Experts；冻结 v140 锚点+硬优势门 | bounded correction、hard gate、evidence scale | correct−baseline +0.2676pp，CI 为正；correct−coordinate −0.0192pp；门激活约17% | 基线保护改善，但丢失正确坐标特异性，不能归因于几何 |
| v170 早期 token | 候选局部 PTv3 token 在 SRT 第0/1/2层 prompt CA 后、spatial SA 前读入；第四层消化 | token projector、相对位置、rank-8 私有 CA LoRA、三层门 | 三种子平均在线动作仅 +0.0164pp；2/3 seed 门回零 | 架构方向可行，但训练目标让最优解变成“不使用点云” |
| v171 动态早期 Ground | 延续前三层局部 token 注入，直接训练 Ground/候选推理，decision 保持基线 | 早期桥与门 | 离线三种子均正，平均 +0.8387pp；12 场景 SR@0.25 +16.67pp；66 episode/24 场景 SR@0.25 −10.61pp | 早接入比尾部分数更有潜力，但在线状态分布和重建质量泛化失败；12/24 场景都未见，不是训练集泄漏 |
| v172/v175 | 在 v171 上加整步 trust/reconstruction quality gate | 全局门或冻结强度 | 小样本曾强正，扩大后反转；v172 多种子回选 step0 | 整步单一置信度无法区分同一步内不同候选的好坏 |
| v177/v178 | 重新采集候选级置信度、观测、新鲜度、覆盖率和重建质量；前三层每候选质量门 | v171 早期桥+三层候选质量门 | 数据审计通过；正式三种子均回选 step0 | 门学会降低 harm、提高 decision-wrong 保持率，却同时关掉 rescue；联合重训目标导致整体收缩 |
| v179 | 冻结与旧 b64 同构、按修正后 `official_world` 坐标系重新训练的 `official_ovon_world_v10` adapter，接入真实在线 MTU3D+GGF 链路 | 在线阶段不训练，三种子冻结 adapter | 66 episode 上全部主要指标三种子平均正向 | 当前闭环主效应最好；但不是旧 H800 confirmatory4 checkpoint 的逐位复测，场景少、CI 跨零、缺同批因果对照 |
| v180 预研 | v179 全局语义+候选局部 layer3→4 双分支，候选级 abstention | 尚未正式长训 | 1599 决策可行性审计：OOF gate +1.251pp，5/5 折正，CI 跨零 | 证明存在可部署互补区域；暂让位于直接扩大 v179/v181 的高效率路线 |

## 6. 重点版本详细结果

### 6.1 离线 Ground 最好：旧全局语义 b64

正式交付名：`global_semantic_v2_b64_noappend_confirmatory4`。

结构为：

```text
ZPlusM 点云
→ 冻结 Sonata/PTv3
→ 最多 256 个全局场景 token
→ explicit_global_scene_semantic_query_attention_v1
→ 64 维语义瓶颈
→ MTU3D Grounding residual
→ 冻结 MTU3D decision logits
```

关键设计：

- point-memory append 关闭，避免改变原 MTU3D visual memory 归一化；
- 不把点云直接拼到 `mv` memory；
- 只修改 Ground，不修改 object/frontier decision；
- 位置无关，重点利用 PTv3 全局场景语义；
- MTU3D 与 PTv3 全冻结，训练全局语义适配器和校准。

第四确认集为 5 个场景×64 决策=320 条，与训练、selection、calibration 的身份区间隔离。

| Seed | Baseline Ground | Fused Ground | Baseline Joint | Fused Joint | Baseline loss | Fused loss |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 35.31% | 38.75% | 33.13% | 33.75% | 0.836673 | 0.761980 |
| 123 | 35.31% | 41.88% | 33.13% | 35.00% | 0.836673 | 0.760825 |
| 777 | 35.31% | 39.06% | 33.13% | 34.06% | 0.836673 | 0.762379 |
| 三种子均值 | **35.31%** | **39.90%** | **33.13%** | **34.27%** | **0.836673** | **0.761728** |

汇总：Ground **+4.58pp**，Joint **+1.15pp**，3/3 种子 Joint 为正，mean loss 平均下降约 0.07495；no-point 严格回到基线。

这一版本之所以离线突出，是因为全局场景语义比当时稀疏、不完全的候选局部点更容易被利用。它的弱点也来自同一设计：打乱坐标影响很小，因此它证明的是“PTv3 全局语义有用”，不是“精确三维布局有用”。

### 6.2 几何特异性最好：v140

v140 显式构造 PTv3 特征与候选相对几何的交互，并按近、中、远壳层聚合，再用目标条件化 query 产生候选 Ground、geometry residual 和 candidate type logits。

| 指标 | 正确点云 | 坐标打乱 | 正确−坐标 |
|---|---:|---:|---:|
| Ground Top1 | 28.88% | 24.27% | **+4.60pp** |
| Joint | 17.51% | 13.91% | 约 **+3.58pp** |

它说明冻结 PTv3 特征确实保留了可用于导航候选排序的三维信息。但 v140 的绝对 Ground Top1 28.88% 低于冻结 MTU3D 的 33.99%，因此不能直接替换 MTU3D；必须作为少数状态中的互补专家。

### 6.3 严格 OOF 动作最好：v166

v166 是一次较完整的候选局部联合动作融合：

- 每个 MTU3D candidate query 只能 cross-attend 自己的局部 PTv3 token；
- key 包含 PTv3 feature、同源 semantic 和 candidate-relative geometry；
- value 使用 PTv3 feature 与 v140 relative-geometry basis 的乘性交互；
- Ground residual 同时读取局部 cross-attention、v140 final ground logit 和 geometry residual；
- Decision residual 使用 v140 candidate type logits 与局部证据；
- 初始扫描阶段关闭 decision residual；
- PTv3-zero 时 Ground/Decision 逐位回到冻结 MTU3D+任务适配器基线。

正式协议覆盖 145 个 official HM3D train 场景、每种子 6640 个外层 OOF 决策、5-fold×3-seed。

| Seed | Baseline action | Correct action | Coordinate action | Correct−baseline | Correct−coordinate |
|---:|---:|---:|---:|---:|---:|
| 42 | 26.5813% | 27.1687% | 26.9428% | +0.5873pp | +0.2259pp |
| 123 | 26.5964% | 27.0934% | 26.8223% | +0.4970pp | +0.2711pp |
| 777 | 26.3705% | 27.2440% | 26.8825% | +0.8735pp | +0.3614pp |
| 聚合 | — | — | — | **+0.5645pp** | **+0.2948pp** |

场景聚类 CI：correct−baseline `[+0.2380,+0.9052]pp`；correct−coordinate `[+0.0825,+0.5100]pp`。PTv3-zero 精确基线。

它没有通过当时人为设置的“均值至少 +1pp”门槛，但在用户接受小增益的当前研究口径下，这是最稳定的现代离线融合证据。

### 6.4 当前在线主效应最好：v179

v179 在线测试阶段没有重新训练模型，而是在修复后的真实在线 MTU3D+GGF 链路中冻结复测三个 `official_ovon_world_v10` adapter。它们沿用旧 `global_semantic_v2_b64_noappend` 的结构（256 个点 token、64 维全局语义瓶颈、no-append、只对 Ground 施加 residual），但已针对修正后的 MTU3D Stage-2 `official_world` 坐标系重新训练。

这里必须区分“同一融合结构”与“同一 checkpoint”。发布前的张量级 provenance 审计确认：旧 H800 `confirmatory4` seed42 文件 SHA 为 `5e1f3604...`，归一化 state-dict 指纹为 `248c2450...`；v179 seed42 文件 SHA 为 `8b590067...`，归一化 state-dict 指纹为 `b24a237b...`。两者结构和 `best_step=1632` 相同，但张量不同，且后者额外声明 `stage2_coordinate_frame=official_world` 与 Stage-2 checkpoint SHA。因此 v179 是**坐标修正后同构模型的冻结大样本在线测试**，不能写成旧离线 `+4.58pp` 权重文件本身的逐位在线复测。

实验规模：66 episode、13 场景、六类目标各 11 条；baseline+3 seeds 共 264 条轨迹和 264 个视频。与旧 12 条 episode identity 重叠为 0；场景有 5 个重叠、8 个新增。

| 条件 | SR@0.10 | SPL@0.10 | SR@0.25 | SPL@0.25 | SoftSPL | 最终 DTG（m） |
|---|---:|---:|---:|---:|---:|---:|
| MTU3D baseline | 37.88% | 11.79% | 65.15% | 18.19% | 20.64% | 1.924 |
| seed42 | 34.85% | 11.43% | 63.64% | 18.44% | 21.95% | 1.616 |
| seed123 | 40.91% | 12.86% | 69.70% | 19.50% | 21.61% | 1.654 |
| seed777 | 40.91% | 12.44% | 68.18% | 18.95% | 21.36% | 1.790 |
| 三种子逐 episode 均值 | **38.89%** | **12.25%** | **67.17%** | **18.96%** | **21.64%** | **1.687** |
| 相对 baseline | **+1.01pp** | **+0.46pp** | **+2.02pp** | **+0.77pp** | **+1.00pp** | **−0.237** |

配对不确定性：

| 指标 | 平均收益 | Episode bootstrap 95% CI | 场景聚类 95% CI |
|---|---:|---:|---:|
| SR@0.10 | +1.01pp | [−3.54,+6.06]pp | [−2.74,+6.92]pp |
| SPL@0.10 | +0.46pp | [−0.90,+2.04]pp | [−0.46,+1.89]pp |
| SR@0.25 | +2.02pp | [−2.53,+7.58]pp | [−1.88,+6.32]pp |
| SPL@0.25 | +0.77pp | [−0.80,+2.58]pp | [−0.46,+2.16]pp |
| SoftSPL | +1.00pp | [−0.40,+2.62]pp | [−0.12,+2.27]pp |
| DTG 降低 | 0.237m | [0.018,0.515]m | [−0.030,0.478]m |

机制审计：

| Seed | Ground 全局 argmax 改变 | 实际轨迹分叉 episode | 分叉后 DTG 改善/退化 |
|---:|---:|---:|---:|
| 42 | 49/404 | 25/66 | 12/13 |
| 123 | 27/401 | 17/66 | 10/7 |
| 777 | 17/398 | 10/66 | 6/4 |

所以点云确实改变了真实动作，不是“又训练了一些参数但点云没用”。不过 seed42 的 SR 下降，新 8 场景 SR@0.25 平均 −0.69pp，所有场景聚类区间跨零；因此最合适表述为“方向一致的在线主效应点估计”，不能写成统计稳定提升。初版分析器曾错误地把 `SR@0.10` 的 STOP 要求复用于 `SR@0.25`；这里的数值已经按 MTU3D `≤0.25m`、不要求 STOP 的口径从原始轨迹重算，原始实验不变。

### 6.5 当前在线因果对照最好：v166 固定 12 场景

这组包含 baseline、correct、PTv3 前坐标破坏、PTv3-zero 四组，共 12 个场景×3 seeds×4 条件=144 个视频。

| 条件 | SR@0.10 | SR@0.25 | SPL@0.10 | SPL@0.25 | SoftSPL | DTG（m） |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 19.44% | 52.78% | 4.48% | 13.42% | 18.44% | 1.6675 |
| Correct | 16.67% | **61.11%** | 4.45% | **13.49%** | 17.41% | **1.0996** |
| Coordinate | 8.33% | 52.78% | 2.46% | 11.06% | 16.58% | 1.0073 |
| PTv3-zero | 与 baseline 逐位一致 | 与 baseline 一致 | 与 baseline 一致 | 与 baseline 一致 | 与 baseline 一致 | 与 baseline 一致 |

正确点云相对基线：SR@0.25 +8.33pp、DTG 改善 0.568m，但 SR@0.10 −2.78pp、SoftSPL −1.03pp。正确点云相对坐标打乱：SR@0.10/0.25 均 +8.33pp，SPL@0.10 +1.991pp，后者场景聚类 CI `[+0.238,+4.407]pp`。

这证明正确坐标在闭环中可能有用，但 seed42/123/777 的 SR@0.25 correct−baseline 分别约 +41.67pp、−16.67pp、0pp，种子异质性很大。

## 7. 为什么离线优势难以转成在线 SR/SPL

### 7.1 历史离线标签曾与真实在线动作错位

早期 Ground 在 teacher 指定的候选类别内评价；在线部署则先由冻结 MTU3D 预测 object/frontier，再在预测类别内选候选。数据审计显示冻结 baseline decision 正确率约 72.62%，约 35.70% 的 v140 名义 rescue 出现在在线无法执行的 decision-wrong 行。

从 v161 起已使用 predicted-class online action 口径，但 v140、旧 b64 等历史 Ground 大增益不能直接等价为同量级 SR 提升。

### 7.2 单步准确率与闭环轨迹不是同一分布

大量离线缓存来自 baseline rollout。一旦融合策略第一步与 baseline 分叉，后续 RGB-D、累计点云、候选集合、可见区域和 MTU3D 状态都会变化。66 episode 审计中，点云策略和基线发生动作分叉的比例可达约 42%。

因此离线多救回一个决策，可能在闭环中打开更好的探索路径；也可能进入从未训练过的状态并连续放大一次错误。在线方差天然比离线 Ground 大。

### 7.3 点云专家有互补信息，但绝对能力弱于 MTU3D

v140 相对坐标打乱 +4.60pp，证明有几何信息；但它的绝对 Top1 又低于 MTU3D 5.11pp。最优策略不是让点云普遍覆盖 MTU3D，而是只在 MTU3D 犹豫、局部重建可靠且点云专家有明确优势时修正。

v166 的门几乎全开，导致小离线优势改写大量在线状态；v169/v170 又过度保守，退化为几乎不用点云。当前尚未学到稳定的 rescue/harm 分界。

### 7.4 表示有效不等于接口能保留它

v140 的几何特异性存在于最终 logits、geometry residual 和 type logits。v159 只把中间 context 交给冻结 MTU3D layer4/head，希望它重新解码出同样排序，结果 +4.60pp 的正确−坐标差衰减到 0。

这说明“PTv3 输出已经进入模型”和“MTU3D 最终动作有效使用它”是两件事。融合位置、目标条件化、候选所有权、残差尺度和 checkpoint 目标都会造成信息损失。

### 7.5 全局质量不能代表候选级质量

同一步中可能同时有一个高质量 object candidate 和多个稀疏/陈旧 frontier candidate。v172/v175 的整步 trust gate 只能全开或全关；v178 虽改为候选级质量门，却在联合训练中同时关闭 harm 和 rescue。

更合理的门应估计每个候选、每个决策的增量价值，而不是仅根据整幅地图的总体可信度缩放全部点云。

### 7.6 小样本闭环容易出现很大的假阳性

v167 两场景、v171 12 场景和 v175 两 episode 都曾出现强正结果，扩大后反转。v171 的 12 场景和 24 场景均相对 official HM3D train 未见，12 场景并不在 v171 训练中；差异来自 episode 难度、种子、动作分叉和有限场景，而不是已发现的训练集泄漏。

## 8. 当前证据能支持什么

### 8.1 已经可以支持

1. ZPlusM 实时累计点云可以稳定送入冻结 PTv3，并产生可审计的三维特征。
2. PTv3 点云分支能改变 MTU3D candidate query、Ground logits 和真实闭环动作；PTv3-zero 精确基线排除了“只是多训练了参数”的解释。
3. 旧全局语义 b64 在独立离线确认集上稳定改善 Ground 和 Joint。
4. v140 证明正确坐标相对坐标打乱具有明显候选排序优势。
5. v166 在完整场景隔离 OOF 中取得小而跨种子稳定、且对正确坐标敏感的在线动作增益。
6. v179 在 66 episode 真实闭环中，两种 SR/SPL、SoftSPL 和 DTG 的三种子平均点估计全部优于基线。

### 8.2 仍不能支持

1. 不能声称点云已经在任意场景、任意种子下稳定提高 ObjectNav。
2. 不能把旧 b64 的 +4.58pp Ground 写成 +4.58pp SR；两者任务口径不同。
3. 不能仅以正确点云高于坐标打乱代替正确点云高于 MTU3D 基线。
4. 不能把 GGF 结果作为纯端到端低层控制 leaderboard 成绩。
5. 尚未完成同一冻结融合器在 VLN-CE 上的正式验证。

## 9. v181 扩大复测：正在补足的证据

v181 继续冻结 v179 的三个 `official_ovon_world_v10` b64 同构 adapter，不重新训练，不根据在线结果调阈值。它使用另一份已审计的 66 episode、24 场景 selection：

- 相对 v179 有 58 个全新 episode identity；
- 有 11 个新场景，场景总数从 13 扩到 24；
- 条件为 baseline、correct seed42/123/777、PTv3 前 axis-scramble seed42/123/777；
- 总计 66×7=462 条闭环轨迹，全部保存视频；
- 坐标在冻结 PTv3 编码前破坏，feature 和 batch tensor 保持逐位不变，随后重新执行 PTv3；
- 两 episode 烟测中，所有坐标改变率约为 100%，PTv3 均重编码，正确/坐标破坏 Ground logits 最大差达到约 0.041–0.056，视频和链路审计通过。

正式 v181 当前仍在 GPU5/6/7 上运行。首轮两个分片因单卡并发过多触发 OOM，属于资源错误，未生成可计入记录；已用相同代码、参数、episode 和 checkpoint 在 GPU5/7 恢复，不改变实验协议。最终报告将补充：

- baseline/correct/axis 三种子 SR@0.10、SR@0.25、SPL、SoftSPL、DTG；
- correct−baseline 主效应；
- correct−axis 正确坐标因果差；
- 场景聚类 bootstrap 与逐 episode rescue/harm；
- 11 个新增场景分层；
- 全部视频、ZPlusM 接受率、PTv3 重编码和动作分叉审计。

在 v181 完成前，v179 仍是当前闭环主效应最好版本。

## 10. 推荐的后续融合结构

综合所有失败与正证据，下一版不应只调残差倍率，也不应回到全局平均。最合理的结构是“全局低幅语义先验 + 候选局部早/中层几何记忆 + 候选级 abstention”：

```text
实时 ZPlusM 累计点云
        │
        └── 冻结 PTv3 高分辨率逐点特征
                 ├── 全局 256 token → 冻结 b64 低幅语义 Ground 先验
                 └── 每候选 64 个三壳层 token
                         │
             MTU3D layer3 后、layer4 前一次局部 cross-attention
                         │
             候选级质量/优势门：不可靠则严格为零
                         │
                    冻结 layer4 与原任务头
```

设计原则：

- 继续冻结 ZPlusM、PTv3、MTU3D 原主干和原 heads；
- 不把点云平均成单个全局向量；全局分支只保留已经验证有效的低幅场景语义；
- 局部分支每个 candidate 只读自己的三壳层点；
- 只在 layer3→layer4 处注入一次，避免 v171 三层连续放大错误重建；
- 局部 CA 的 Q/K/V/O 可使用独立 rank-8 LoRA，不修改 MTU3D 原 attention；
- 同时保留 PTv3 feature、同源 semantic、相对位置、confidence/observations/freshness/coverage；
- 门控直接学习 `rescue > harm`，关闭时输出严格等于 baseline；
- 训练状态加入 official HM3D train 上的融合策略 rollout，减少 baseline-only covariate shift；
- 先 baseline vs correct 确认小增益，再补 coordinate/wrong/PTv3-zero，避免在无主效应时浪费闭环算力。

## 11. ObjectNav 与 VLN-CE 后续交付标准

### 11.1 ObjectNav

1. 固定融合器、阈值、三个种子和 episode selection；
2. baseline/correct 主效应先跑；
3. 主效应为正后补 PTv3-zero、coordinate、wrong scene、raw RGB-D；
4. 最终扩到完整 390 episode；
5. 同时报告 SR/SPL@0.10 与 MTU3D 兼容的 @0.25、SoftSPL、DTG、碰撞、路径和视频；
6. 报告三种子、逐 episode 配对、场景聚类 CI 和类别分层，不只给最好种子。

### 11.2 VLN-CE

VLN-CE 不能直接复用 ObjectNav 的目标类别 adapter。应固定通用 ZPlusM→PTv3→候选局部 token 接口，在语言 prompt 条件下训练独立 VLN-CE task adapter，并保持相同因果对照。指标至少包括 SR、SPL、nDTW、SDTW、路径长度、最终导航误差和视频。

## 12. 主要证据与归档索引

核心报告：

- `D:\Desktop\Nav3R\reports\20260804_PTV3重建到理解导航拼接方案.md`
- `D:\Desktop\Nav3R\reports\20260815_Nav3R_冻结PTv3独立PointMemory_LoRA三种子结果与下一方案.md`
- `D:\Desktop\Nav3R\reports\20260815_Nav3R_PTv3_MTU3D_v19异常修复与下一方案审批报告.md`
- `D:\Desktop\Nav3R\reports\v159_v140_online_bridge_20260819\v159三种子离线到MTU3D迁移诊断_20260819.md`
- `D:\Desktop\Nav3R\reports\v159_v140_online_bridge_20260819\v161_feasibility_audit\v161端到端OOF最终审计与下一版方案_20260819.md`
- `D:\Desktop\Nav3R\github_release_20260807\reports\v166_joint_action_fusion_20260819\objectnav_online_20260820\v166_ObjectNav在线实验阶段报告_20260820.md`
- `D:\Desktop\Nav3R\reports\v170_early_ptv3_token_srt_20260820\v170候选级PTv3早期Token注入MTU3D方案_20260820.md`
- `D:\Desktop\Nav3R\reports\v178_early_quality_20260822\v178候选置信度早期融合方案与实验记录_20260822.md`
- `D:\Desktop\Nav3R\reports\v179_global_semantic_b64_large66_20260822\v179旧全局语义b64大样本ObjectNav复测报告_20260822.md`

核心机器可读结果：

- `D:\Desktop\Nav3R\reports\ptv3_global_semantic_v2_b64_noappend_confirmatory4_causal_audit.json`
- `D:\Desktop\Nav3R\reports\v140_gate_diagnostic_20260819\sources\objectnav_v140_three_seed_gate_20260818.json`
- `D:\Desktop\Nav3R\github_release_20260807\reports\v166_joint_action_fusion_20260819\formal_oof_r2_20260820\v166_e2e_oof_aggregate.json`
- `D:\Desktop\Nav3R\reports\v169_selective_poe_oof_20260820\v169_selective_poe_oof_aggregate.json`
- `D:\Desktop\Nav3R\reports\20260822_本周实验总结_sources\v171_offline_aggregate.json`
- `D:\Desktop\Nav3R\reports\20260822_本周实验总结_sources\v171_fresh66_analysis.json`
- `D:\Desktop\Nav3R\reports\v179_global_semantic_b64_large66_20260822\v179_large66_analysis.json`
- `D:\Desktop\Nav3R\reports\v179_global_semantic_b64_large66_20260822\v179_large66_mechanism_audit.json`
- `D:\Desktop\Nav3R\reports\v180_layer3_candidate_abstention_20260822\feasibility_r2.json`

## 13. 最终结论

目前已经得到的最强组合证据是：

1. 旧全局语义 b64 证明 ZPlusM→PTv3 的三维场景语义可让冻结 MTU3D Ground 离线提高约 4.58pp；
2. v140 证明候选局部正确坐标相对坐标打乱具有约 4.60pp 的离线几何特异性；
3. v166 证明这种信息可以在严格场景隔离 OOF 中产生约 +0.56pp 的真实部署动作小增益，并保留约 +0.29pp 的坐标特异性；
4. v179 证明冻结的 `official_world` 坐标修正版 b64 同构 adapter 在 66 episode 闭环中能让所有主要导航指标的三种子平均点估计方向一致地优于 MTU3D 基线；它不是旧 H800 `confirmatory4` checkpoint 的逐位复测。

这已经排除了“PTv3 完全没有进入导航系统”或“指标变化只来自多训练参数”的解释。尚未完成的是把离线语义/几何优势变成跨新场景、跨种子、带同批因果对照且置信区间稳定的 ObjectNav 主效应。v181 将直接检验这一缺口；若仍只出现小而不稳的增益，后续应采用第 10 节的双分支候选级 abstention 结构，而不是继续重复尾部分数缩放。
