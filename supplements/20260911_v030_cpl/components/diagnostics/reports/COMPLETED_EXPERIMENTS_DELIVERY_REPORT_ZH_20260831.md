# `NEW_EXPERIMENTS_PLAN_20260831_ZH.md` 补做实验执行结果与阶段交付报告

日期：2026-09-01  
对应计划：`paper/icra2027/versions/v011/NEW_EXPERIMENTS_PLAN_20260831_ZH.md`  
报告范围：逐项回答计划中的 E0–E5 做了什么、完成到什么程度、得到什么结果，以及哪些项目仍不能写入论文。

## 1. 执行结论

本轮补做实验已经完成了计划中最重要的三项实证工作：

1. **E0 完成。** 从 v191 的原始 3×320 条轨迹严格重算 STOP-aware 0.25 m 指标，闭合了论文 headline 指标可能被误解为 Habitat Success 的风险。正确 ZPlusM 点云将 `StopSR@0.25` 从 **41.5625%** 提升至 **51.8750%**，即 **+10.3125 pp**；14 场景聚类 bootstrap 95% CI 为 **[+4.9689,+15.9699] pp**。
2. **E1 完成。** 在固定 66-episode 面板上关闭 v183 active-class arbiter。去掉仲裁后 `StopSR@0.25` 从 **60.6061%** 降至 **42.4242%**，即 **−18.1818 pp**，说明保守仲裁确实是当前在线闭环收益的重要组成部分。
3. **E2 完成。** 完全不复用第一轮 48/66 部分记录，在干净 GPU 窗口从 index 0 重跑 66/66。`every_observation` 将地图提交从 6,796 增至 12,578，并新增 5,786 次纯转向提交，但所有二值导航指标与 v187 control 完全相同；只有 1/66 条 primitive action trace 分叉，SoftSPL 轻微下降 0.000323，最终 DTG 平均恶化 0.0251 m。

计划中的效率补充完成了一半：**E3 的既有日志延迟重分析已经完成，峰值 GPU/CPU memory profiling 尚未执行**。E2 第一轮 48/66 的失败仍单独保留且禁止性能解释，完整 r2 才是正式结果。E4 已完成数据、环境、代码和预注册准备，但尚未运行 smoke/formal。E5 完成了启动前可行性审计，发现不可变 runner 只接纳预选择 seed123，因此没有伪造 seed42/777 的“同协议在线结果”。

因此，本轮不是 E0–E5 全部结项，而是：**P0 E0 完成；P1 E1 与 E2 完成；E3 延迟部分完成；E4/E5 没有性能结果。**

## 2. 对照原计划的总状态

| ID | 原计划任务 | 原计划优先级/规模 | 实际执行 | 当前状态 | 论文可用结论 |
|---|---|---|---|---|---|
| E0 | 从 v191 raw JSONL 重算 STOP-SR/SPL@0.25，并提取延迟 | P0；0 条新轨迹 | 读取 baseline/correct/raw 各 320 条原始轨迹，100,000 次场景 bootstrap | **完整完成** | STOP-aware 主增益成立；延迟已量化 |
| E1 | 关闭 v183 active-class arbiter | P1；新增 66 条，复用 immutable v187 correct | 完成 66 条 no-v183，固定 selection/权重/任务头/其余链路 | **完整完成** | 删除 v183 明显退化，仲裁有实际作用 |
| E2 | 把 commit schedule 改为 every_observation | P1；新增 66 条 | r1 48/66 fail-closed 后保留；r2 从头完成 66/66、66 视频及全部审计 | **完整完成** | 额外提交无二值收益，保留 translation-gated commit 更合理 |
| E3a | 从既有日志重算延迟 | P1；0 条新轨迹 | 随 E0 完成 | **完整完成** | 可报告 archived-run latency；不支持 real-time |
| E3b | 12–24 条 paired peak-memory profiling | P2；当前冻结为 12×2 | selection、instrumented worker、预注册已冻结 | **未运行** | 不能报告显存/RSS 数字 |
| E4 | 六通道 continuous-confidence 输入干预 | P2；33 sequences×4 arms | 数据、环境、4 个干预、预注册和代码包已准备 | **smoke/formal 未运行** | 不能声称 confidence 有效或无效 |
| E5 | seed42/777 小面板 | P3；条件允许才运行 | 完成不可变 runner admission 审计 | **不具备原协议直接运行资格** | 只能披露在线闭环仍为 selected seed123 |

按计划中的推荐包划分：

- **包 A（零新增轨迹）**：E0 与延迟已完成；指标文案已在本报告和复现说明中改为 `Prox@0.25`/`StopSR@0.25`。历史文件作为真实性原件不覆盖修改，而是显式登记其口径漂移。
- **包 B（最小推荐）**：E1 已完成；短 memory profiling 未完成，所以包 B 尚差 E3b。
- **包 C（较完整）**：E2 已完成；E4 尚未运行，因此包 C 尚未完成。

## 3. 实验基座与公平性

E0–E5 没有重新选择一个更有利的新模型。它们建立在已经恢复并核验的 v182/v187/v189/v191 链路上：

- v182 训练候选条件化的局部 PTv3 点云适配器；
- v187 固定 v182 seed123，使用 v183 active-class arbiter 和 v186 `defer_commit_until_translation` 做 66 条在线评估；
- v189 不改权重，补齐坐标打乱、raw RGB-D、PTv3-zero、semantic 和 wrong-scene 对照；
- v191 仍不改权重，在相同 14 个场景增加 320 个新 episode identity。

所有正式在线版本使用同一 v182 seed123 adapter：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

共享 ObjectNav task adapter：

```text
ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45
```

E0 只重新计算指标；E1 只关闭 v183；E2 只改变 commit schedule。对应 selection、adapter、task adapter、ZPlusM、PTv3、MTU3D、500 步预算、初始扫描和导航指标均冻结。smoke/诊断不用于换样本、改阈值或选择有利结果。

## 4. E0：STOP-aware 0.25 m 指标重分析

### 4.1 原计划要解决的问题

原计划指出仓库同时存在两种 0.25 m 定义：

- 历史 MTU3D-aligned `success_025m`：只要求 `final_dtg_m <= 0.25`，不要求 STOP；
- Habitat-style Success：必须调用 STOP，并满足距离阈值。

因此普通地写“SR@0.25”会让读者误以为它一定要求 STOP。E0 的目标不是补跑轨迹，而是从 v191 原始 action trace 精确恢复 STOP，并同时报告：

```text
Prox@0.25          = 1[final_dtg_m <= 0.25]
StopSR@0.25-strict = 1[stop_called and final_dtg_m < 0.25]
StopSR@0.25-MTU3D  = 1[stop_called and final_dtg_m <= 0.25]
```

对应 SPL 均使用 `success × d0 / max(d0, path_length)`。

### 4.2 实际执行

- 数据：v191 fresh320 的 baseline、correct、raw RGB-D 三组，各 320 条；
- 场景：14 个；
- 新轨迹：0；
- 配对：三个条件 identity 集合严格相同；
- 审计：原归档 `success_010m`、`success_025m` 和 SPL 从 raw 字段逐条重算一致；
- 统计：episode 点估计、scene-equal 点估计、100,000 次场景聚类 bootstrap、rescue/harm/tie；
- 重放：真实性恢复后又独立执行一次，逐 episode CSV SHA 与首次结果完全一致。

### 4.3 完整结果

| 条件 | StopSR@0.10 | Prox@0.25 | StopSR@0.25 | StopSPL@0.25 | SoftSPL | 最终 DTG |
|---|---:|---:|---:|---:|---:|---:|
| Frozen MTU3D baseline | 20.0000% | 41.8750% | 41.5625% | 0.09026 | 0.14552 | 3.114 m |
| Correct ZPlusM | **22.5000%** | **52.5000%** | **51.8750%** | **0.12332** | **0.16436** | **2.769 m** |
| Raw RGB-D | 19.3750% | 41.2500% | 40.6250% | 0.08935 | 0.14679 | 3.128 m |

Correct 相对 baseline：

- `StopSR@0.25`：**+10.3125 pp**；
- scene-equal `StopSR@0.25`：+10.2763 pp，95% CI **[+4.9689,+15.9699] pp**；
- `StopSPL@0.25`：+0.03306；scene CI `[+0.01739,+0.05285]`；
- SoftSPL：+0.01884；scene CI `[+0.00721,+0.03257]`；
- 最终 DTG：改善 0.344 m；scene CI `[+0.077,+0.609] m`；
- StopSR@0.25 逐 episode：54 rescue、21 harm、245 tie。

Correct 相对 raw RGB-D：

- `StopSR@0.25`：**+11.25 pp**；
- scene-equal 增益 +11.2221 pp，95% CI `[+5.9147,+16.8400] pp`；
- 逐 episode：57 rescue、21 harm、242 tie。

严格 `<0.25` 与 MTU3D-compatible `<=0.25` 在这批记录上数值相同，说明没有恰好落在 0.25 m 边界、足以改变汇总的样本。

### 4.4 STOP 行为闭环

| 条件 | STOP 调用数 | STOP 率 | 曾进入 0.25 m 但未 STOP | 最终在 0.25 m 内但未 STOP |
|---|---:|---:|---:|---:|
| Baseline | 288/320 | 90.0000% | 8 | 1 |
| Correct | 288/320 | 90.0000% | 8 | 2 |
| Raw RGB-D | 287/320 | 89.6875% | 10 | 2 |

Correct 与 baseline 的 Prox 增益为 +10.6250 pp，严格 StopSR 增益为 +10.3125 pp，两者接近；correct 和 baseline “曾进入 0.25 m 但未 STOP”的数量也相同。由此可以排除“主要增益只是接近目标但不停止”的解释。

### 4.5 E0 对论文的直接修改建议

- 主表把旧 `success_025m` 改名为 **Prox@0.25**，把对应 SPL 改名为 **ProxSPL@0.25**；
- 摘要 headline 优先使用新补做的 **StopSR@0.25 = 41.56%→51.88%**；
- 继续保留 StopSR/SPL@0.10、SoftSPL 和 DTG，避免只展示一个阈值；
- 历史脚本/报告中的错误 metadata 作为恢复原件保留，但发布说明必须指出它们不参与正式计算且与真实公式不一致。

## 5. E1：关闭 v183 active-class arbiter

### 5.1 原计划要解决的问题

v183 会在点云分支改变 object/frontier 决策类别且证据不满足约束时拒绝点云分支，回退到冻结 baseline。此前只有 exact-null 和输入扰动控制，没有直接回答“这个仲裁是否真的改善闭环结果”。E1 因此是计划中最高优先级的新轨迹实验。

### 5.2 实际执行与完整性

- 固定 v187 的 66 条 selection、14 场景；
- control：immutable v187 correct；
- treatment：同一模型和数据，只设置 `OBJECTNAV_V183_ACTIVE_CLASS_SAFE=0`；
- 新增轨迹：66；control 不重跑；
- adapter/task adapter SHA、identity、500 步预算、初始扫描、v186 schedule、指标公式不变；
- treatment 66/66 记录、66/66 视频、链路与 ZPlusM 审计全部通过；
- 远程目录 98 个文件、589,592,029 bytes，已逐文件建立 SHA256 inventory。

### 5.3 结果

| 指标 | 完整 v187 correct | no-v183 | no-v183 − control |
|---|---:|---:|---:|
| StopSR@0.10 | 19.6970% | 13.6364% | −6.0606 pp |
| StopSR@0.25 | 60.6061% | 42.4242% | **−18.1818 pp** |
| StopSPL@0.25 | 0.15780 | 0.11454 | −0.04327 |
| SoftSPL | 0.18099 | 0.14105 | −0.03994 |
| 最终 DTG | 2.379 m | 3.673 m | 恶化 1.293 m |
| STOP 率 | 93.94% | 83.33% | −10.61 pp |

场景等权 StopSR@0.25 变化为 −15.36 pp，95% CI `[-30.00,+0.71] pp`；逐 episode为 5 rescue、17 harm、44 tie。DTG 的场景 CI 完全位于退化方向。

### 5.4 机制统计

完整 v183 control 共记录 1,082 个决策，其中：

- v183 接受点云分支 696 次，拒绝 386 次，接受率 64.33%；
- 审计检测到 205 次点云分支会改变 object/frontier 类别；
- 仲裁后最终决策类别变化被安全约束吸收。

no-v183 treatment 共 714 个决策，点云分支在 309 次决策中改变 argmax。两个条件的轨迹长度不同，因此决策总数本身不是性能指标；它们用于证明开关真实改变了在线机制，而不是环境变量未生效。

### 5.5 结论

E1 的结果方向与“v183 是有效 recovery/abstention 机制”的论文叙事一致。更精确的表述是：**在冻结的 66-episode 面板上，允许所有点云残差无条件进入会显著破坏闭环导航；active-class-safe arbiter 通过拒绝风险更新保护强 MTU3D 基线。**

该实验不能证明 v183 在所有场景或所有 adapter 上都最优，也不能把 v183 与 v186 状态同步的贡献混为一谈。

## 6. E2：every_observation commit schedule removal

### 6.1 原计划要解决的问题

E2 只把：

```text
defer_commit_until_translation → every_observation
```

其含义是移除 translation-gated map commit，而不是删除质量门、回滚和整个 transaction。v183 和其余模型、阈值、selection 都应保持不变。

### 6.2 第一轮失败与完整 r2

r1 在 48/66 后因 index 43 首决策前无合格点缓存而 fail-closed。48 条部分记录继续保留，且仍禁止性能解释。隔离双 schedule 复现随后证明同一 identity 两组都可完成 11/11 次初始重建并进入首动作。

2026-09-01 的 r2 在结果产生前冻结 clean-rerun amendment，不复用 r1 记录，不改模型、样本、质量门、阈值和单变量定义，从 index 0 完整执行：

- 66/66 记录、66/66 视频、14 场景；
- identity、adapter/task-adapter SHA、single-variable contract 全部通过；
- treatment/control 指标公式各逐条重算 66 条，0 mismatch；
- index 43 正常完成；
- 链路、视频和 ZPlusM 审计全部通过；
- 远程 inventory：100 files、524,344,498 bytes、0 symlink。

### 6.3 导航结果

| 指标 | v187 control | every-observation r2 | r2 − control |
|---|---:|---:|---:|
| StopSR@0.10 | 19.6970% | 19.6970% | 0 pp |
| StopSPL@0.10 | 0.039927 | 0.039927 | 0 |
| Prox@0.25 | 60.6061% | 60.6061% | 0 pp |
| StopSR@0.25 | 60.6061% | 60.6061% | 0 pp |
| StopSPL@0.25 | 0.157803 | 0.157803 | 0 |
| SoftSPL | 0.180989 | 0.180666 | −0.000323 |
| 最终 DTG | 2.37937 m | 2.40448 m | 恶化 0.02510 m |

所有二值指标为 0 rescue、0 harm、66 tie；SoftSPL/DTG 为 0 rescue、1 harm、65 tie。配对 action 审计显示 65/66 条 primitive action trace 完全一致，59/66 条高层 decision signature 一致。唯一动作分叉样本从 primitive step 107 开始分叉，仍是二值失败，但其 SoftSPL 下降 0.021342、最终 DTG 恶化 1.65686 m，完全解释总体的轻微连续退化。

### 6.4 机制与解释

`every_observation` 的变量确实生效：map commit 从 6,796 增至 12,578（+85.08%），产生 5,786 次 control 中不存在的 rotation-only commit；两组 reconstruction request 都是 12,578。完整 r2 的 ZPlusM 接受率为 89.27%，没有出现 worker exception 或无缓存故障。

因此，E2 的可写结论是：**每观测提交显著增加地图提交开销，却没有改善任何二值导航指标，且只让 1/66 条低层动作轨迹发生分叉并轻微恶化连续进度；当前 translation-gated commit 是更高效、略安全的选择。** 这不否定点云本身的价值，因为 control 和 treatment 都使用同一 v182 点云融合模型。

## 7. E3：延迟完成，峰值内存待补

### 7.1 已完成的 archived-log latency

计划要求从既有记录提取 episode、worker 和 round-trip 的 P50/P95。该部分已经随 E0 完成，无需新增 960 条轨迹。

| 条件 | episode P50/P95 | 全部决策 worker P50/P95 | 全部决策 round-trip P50/P95 |
|---|---:|---:|---:|
| Baseline | 41.97 / 141.56 s | 1.859 / 7.311 s | 2.251 / 7.898 s |
| Correct ZPlusM | 241.63 / 715.54 s | 2.537 / 7.360 s | 2.917 / 7.805 s |
| Raw RGB-D | 217.07 / 626.11 s | 2.615 / 9.300 s | 2.997 / 9.679 s |

Correct 的初始扫描后首次决策 worker P50/P95 为 2.375/3.366 s；后续重建/commit 决策为 2.558/9.523 s。端到端 episode 时间明显增加，不能声称 real-time。

原始记录没有把 GPU 型号、并发度和视频编码是否计入整理成统一的 per-row 字段；预注册要求“不可从缺失信息推断”。因此这些 latency 可作为冻结运行的经验开销，不应被外推成单进程纯模型 benchmark。

### 7.2 尚未运行的 peak-memory profiling

E3b 已完成以下准备：

- 从 v187 selection 按类别顺序预先固定 12 条，每类 2 条，不读取结果选样本；
- baseline/correct 配对，共计划 24 条轨迹；
- instrumented worker 只插入 CUDA peak counter 与 `/proc/self/status` RSS/HWM 读取；
- 每个 episode 使用新 worker process；
- 预注册输出包括 max allocated/reserved、RSS/HWM、P50/P95/absolute peak、点数和 trusted voxel 数。

正式 GPU profiling 尚未运行，所以本报告没有显存、reserved memory 或进程 RSS 结果。原计划“短 profiling”仍是最明确的未完成 P1/P2 项目。

## 8. E4：continuous-confidence 输入干预准备完成，实验未运行

### 8.1 原计划

E4 不是把六通道模型改成五通道，而是在 `in_chans=6`、权重、depth、mask 和几何不变时，只改变第六个 continuous-confidence channel：

1. natural；
2. valid pixel 设为 1；
3. valid pixel 设为预注册常数 0.5；
4. valid support 内固定 seed shuffle。

正式范围为 6 个 HM3D、18 个 7Scenes、9 个 Neural RGB-D sequence，即 33 sequences×4 arms=132 个 arm-sequence evaluations。

### 8.2 已完成准备

- 六通道 ZPlusM 权重、MVSplat 权重和运行环境身份均已冻结 SHA；
- 旧机数据直接流式迁入新机，没有经过本地；
- HM3D processed data、7Scenes/NRGBD archive、环境 freeze 和 normalized manifest 已登记；
- 四种干预 helper、HM3D/external evaluator、分析器和运行脚本已进入本地交付目录；
- 预注册规定 smoke 只用三个固定 identity，不能改变 formal membership、阈值或结果方向门。

### 8.3 当前结果边界

E4 smoke 和 formal 都没有运行，因此目前没有 raw/metric accuracy、completeness、normal consistency 或 paired bootstrap 结果。资产准备不能写成“confidence 有帮助”，也不能写成“confidence 无影响”。

## 9. E5：其它 v182 种子的在线可行性审计

### 9.1 原计划条件

只有当 seed42/777 checkpoint、training report、task adapter 和 fail-closed hash 能被当前 runner **直接**加载时，才允许各跑 66 条 correct；否则不为赶截稿修改协议。

### 9.2 审计结果

- seed42、123、777 的权重均真实存在且 SHA 已验证；
- v182 aggregate 预先选择 seed123；
- 当前不可变 worker 的 `validate_v182_training_report` 同时要求 seed 与 adapter SHA 等于聚合报告中的 selected seed/SHA；
- 所以 seed42/777 `directly_loadable_by_immutable_runner=false`；
- 没有启动 GPU、没有训练、没有在线 episode。

结论为 `not_eligible_under_immutable_runner`，不是性能失败。若论文需要在线三种子，应建立一个新的、在看结果前冻结的通用 seed admission 协议，而不是为 seed42/777 绕过验收。

## 10. 本轮补实验实际补强了哪些论文证据

### 10.1 已补强

- **指标定义风险闭合**：E0 证明 +10 pp 不是“不 STOP 的 proximity 假增益”；
- **恢复/拒绝机制消融**：E1 直接验证 v183 removal 明显退化；
- **效率透明度**：已有轨迹的 latency 已报告，且明确不宣称 real-time；
- **提交时机消融**：E2 完整证明 `every_observation` 额外提交没有带来二值收益；
- **负结果与故障透明度**：E2 r1 不完整运行没有被删掉或包装成性能，r2 也按零/轻微负向方向如实报告；
- **复现透明度**：E0/E1/E2 raw 输入、selection、代码、SHA、远程 inventory 和报告形成闭环。

### 10.2 尚未补强

- peak GPU/CPU memory；
- continuous confidence 的冻结输入敏感性；
- seed42/777 在线方差；
- scene-pristine 新场景闭环泛化。

## 11. 论文建议采用的结果层级

主文优先使用：

1. E0 fresh320 的严格 StopSR/StopSPL@0.25 主表；
2. E1 no-v183 removal 的精简消融；
3. v189 中 baseline/correct/coordinate/raw/PTv3-zero 的因果对照；
4. E2 可作为 schedule/efficiency 消融：提交数 +85.08%，二值指标无变化；
5. 一行 latency 代价与“不支持 real-time”的限制。

附录使用：

- E0 的 Prox、STOP 行为计数、rescue/harm/tie 和详细延迟分桶；
- E1 的 decision-level 仲裁统计；
- E2 r2 的动作分叉、ZPlusM 质量与 r1 历史失败审计；
- v182 离线三种子方向门；
- v191 full386 描述性并集。

不要填入论文结果表：E2 r1 的 48/66、E3b 空结果、E4 空结果、E5 seed42/777 推测值。E2 正式表只允许使用完整 r2。

## 12. 复现与证据入口

机器可读总表：

```text
results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json
```

该文件的 `plan_execution` 按 E0–E5 逐项记录计划、状态和结果来源；由：

```text
code/build_completed_delivery_summary.py
```

从冻结机器 JSON 自动生成，不读取本报告中的手工数字。

专项报告：

- E0：`reports/E0_STOP_AWARE_025_AND_LATENCY_REPORT.md`；
- E1：`reports/E1_NO_V183_FORMAL_REPORT_20260831.md`；
- E2 完整 r2：`reports/E2_EVERY_OBSERVATION_FORMAL_R2_REPORT_20260901.md`；
- E2 r1 历史失败：`reports/E2_EVERY_OBSERVATION_FORMAL_FAILURE_AUDIT_20260831.md`；
- E5：`reports/E5_CURRENT_RUNNER_FEASIBILITY_AUDIT_20260831.md`；
- 复现命令：`REPRODUCE_COMPLETED_EXPERIMENTS.md`；
- 远程资产：`remote_assets/REMOTE_ASSET_MANIFEST.tsv`；
- 本地文件哈希：`LOCAL_DELIVERY_MANIFEST.tsv`。

## 13. 阶段验收结论

以原 `NEW_EXPERIMENTS_PLAN_20260831_ZH.md` 为标准，本轮 E0、E1 和 E2 已形成完整、可写论文的结果；E3 的 latency 部分也已完成。E3b、E4 和 E5 的未完成边界均已明确记录，没有虚构或选择性报告。

当前阶段真实性等级仍为 **TRACEABLE_WITH_MINOR_GAPS**。这里的 gaps 具体指：E3 peak-memory 和 E4 正式干预尚未完成，以及在线多种子和 scene-pristine 扩展仍缺失，而不是 E0/E1/E2 已报告数字缺乏来源。
