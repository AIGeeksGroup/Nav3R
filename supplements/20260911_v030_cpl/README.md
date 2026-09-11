# Nav3R v030 论文复现入口：2026-09-11 后续实验补充文件

本目录以 [v030 论文](paper/v030/root.pdf) 为索引，补充后续实验的代码、冻结配置、结果来源和核验工具。**这不是新的训练或新的导航实验，也不修改过去发布的目录。** GitHub 分支为 `20260911`，PR 目标为 `main`。模型、原始轨迹、训练缓存和视频放在 Hugging Face，代码及轻量证据同时保存在本地。

## 从哪里开始

**本次最终范围以 [RELEASE_SCOPE.md](RELEASE_SCOPE.md) 为准：先代码PR，后精简数据；视频和5877个大特征缓存不上传。HF完成状态见发布回执，不能把旧备份计划当上传完成清单。**

| 你的目的 | 入口 | 是否需要 GPU |
|---|---|---|
| 看懂每项论断对应什么证据 | [论文—实验—数据映射](PAPER_EVIDENCE_MAP.md) | 否 |
| 校验代码/配置是否与本次发布一致 | `python tools/verify_code.py` | 否 |
| 从已存逐回合记录重算表III、表IV、图4和 E1/E2 | [数值复现步骤](REPRODUCE.md) | 否 |
| 从逐序列重建指标重算表II | 同一个 `tools/reproduce_paper.py` | 否 |
| 重新执行冻结权重的 ObjectNav | [冻结推理/训练入口](RUN_EXPERIMENTS.md) | 是 |
| 核验权重、数据是否齐全 | [资产与范围边界](ASSETS_AND_LIMITS.md)、`provenance/` | 校验不需要 |
| 看实际轨迹和额外重建展示 | HF 中原始 simulation 视频及 `qualitative_replays`；[视频说明](VIDEOS.md) | 播放不需要 |

## 最重要的实验对应关系

1. **表II**：五通道 Binary 与六通道 Confidence 的重建比较，6个 HM3D 测试场景与27条外部序列。只能比较冻结评测器的同一指标，不能混入早期 legacy 数值。
2. **表III**：历史 v191 的**320个回合、14场景、三个条件**，共960条轨迹；这里使用补做 E0 的 STOP-aware 指标，不是旧 README 的端点距离 SR。
3. **表IV**：v191_cpl 的**983个回合、36场景、两个条件**，共1966条轨迹。由66+216+701组成，身份不重复。**没有 raw983 条件。**
4. **图4**：v187_cpl/v189_cpl 的**相同66个回合、36场景、10个条件**。这66个回合中的 baseline/correct 已属于983，不是额外独立样本。
5. **VI-D**：E1/E2 的66回合是历史**14场景诊断面板**，不要与图4的36场景66混为一谈。E2 使用完整 clean r2；不完整 r1 只保留作故障溯源。

## 同一融合模型，而不是四套模型

v182 是训练出的候选局部读出器及质量门；v187/v189/v191 和 cpl 是冻结它之后的导航评估协议/规模版本。正式在线均使用 **v182 seed123**，SHA256：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

在线路径：Habitat RGB-D → 六通道 ZPlusM/因果 STream3R → 传感器深度标定与事务式地图准入 → 冻结 Sonata/PTv3 → 候选位置三壳层局部最多64 token → 读出残差/质量门 → **冻结 MTU3D 第3层之后、第4层之前** → 冻结 heads → v183同状态仲裁 → waypoint → GGF基元动作。**不做全局点特征平均。**

重建训练/离线重建评测使用 MVSplat 提示；ObjectNav **不执行 MVSplat或离线选帧**，而使用当前有效传感器深度。请勿把两种输入模式混写。

## 目录设计

```text
20260911_v030_cpl/
  README.md                       唯一总入口
  PAPER_EVIDENCE_MAP.md            按论文表/图定位
  REPRODUCE.md                     CPU原始记录复算
  RUN_EXPERIMENTS.md               推理与训练复跑入口
  ASSETS_AND_LIMITS.md             已备齐/复用/范围外
  VIDEOS.md                        simulation与展示视频的区别
  paper/v030/                     本次明确对应的英文稿及图表源
  tools/                          统一核验与资产恢复工具
  components/cpl_remote/           新机实际冻结源码/selection/protocol
  components/cpl_local/            本地补充统计与报告（历史说明可能过时）
  components/diagnostics/          E0/E1/E2及历史真实性恢复包
  components/reconstruction_frozen_release/  历史发布快照
  components/reconstruction_workspace/       现有重建源码/训练分析依赖
  evidence/                       逐序列指标、冻结声明和轻量报告
  provenance/                     文件SHA、仓库版本、验收回执、资产索引
```

历史组件保留原文和原文件名以便对照预注册；**本总入口的论文映射优先于组件里的早期阶段说明**。`cpl_remote` 是实际源码证据；`cpl_local` 不是对运行历史的覆盖。复算工具只读取原始数据，输出必须指定新目录。

## 公开性与诚实边界

两个仓库核查时均为私有仓库，同事需要相应访问权限。完整数据不是通过“目录存在”来认定：上传后检查 Hub 文件大小/LFS SHA，并验证原始记录来源和统计复算。旧机已按用户要求排除；因此本包不能声称完整包含重建模型从零训练所需的63场景原始集和全部中间状态。详见 [ASSETS_AND_LIMITS.md](ASSETS_AND_LIMITS.md)。

导航结果使用此前参与过开发的验证场景、单个部署种子、模拟器位姿和 navmesh follower；没有声称全新盲测、完整端到端机器人导航或实时性能。PTv3-zero 的同状态 logits 恢复不等于独立闭环轨迹逐步相同。
