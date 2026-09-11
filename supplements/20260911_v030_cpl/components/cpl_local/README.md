# ObjectNav v187_cpl / v189_cpl / v191_cpl

本目录是 `v187`、`v189`、`v191` 的 HM3D ObjectNav-v2 val36 完整覆盖复测包。它保持冻结的 v182 seed123 权重、v132 任务适配器、MTU3D、PTv3、ZPlusM/Stream3R、动作协议与阈值不变，只把历史 14 场景评测扩展为官方 val 的全部 36 场景。

## 三项实验的嵌套关系

- `v187_cpl`：66 个 episode、36 场景、六类各 11 个；运行 `baseline`、`correct`、`coordinate`。
- `v189_cpl`：复用相同 66 个身份和前三组结果，新增 `raw_rgbd`、`ptv3_zero`、`semantic_zero`、`semantic_shuffle`、`wrong_scene_1/2/3`。
- `v191_cpl`：官方 1000 个 val episode 中有 983 个通过预先规定的 navmesh 可达性检查；复用前 66 个身份的 `baseline/correct/raw_rgbd`，对其余 917 个身份补跑这三组，形成完整 983-episode 配对结果。

同一个“episode identity × condition”只执行和统计一次；后续实验通过 SHA 与 identity 集合复用前序轨迹，不把重复结果当成独立样本。

## 冻结模型与融合方式

`correct` 组使用实时无目标 RGB-D，经 ZPlusM/Stream3R 累计重建，随后由冻结 Sonata/PTv3 编码。系统按 MTU3D 候选位置保留最多 64 个局部点 token，按三个距离壳层组织，带相对几何及同源语义；候选条件化更新在 MTU3D Spatial Reasoning Transformer 第 3 层之后、第 4 层之前执行一次，不做全局平均。MTU3D 原始 Stage-1、Stage-2 四层骨干和原始 heads 均冻结。

正式在线部署权重为 v182 seed123：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

## 运行边界

全 36 场景新增了一个预注册的缺失模态处理边界：若某次决策前 ZPlusM
没有产生通过质量门控的点云，该次决策显式弃权到逐位相同的冻结 MTU3D
基线；后续一旦有合格点云，立即恢复原 v182/v183 融合。该规则不改变权重、
点云质量门槛或样本选择，并分别报告点云激活与弃权决策数。详见
`configs/preregistration_amendment_r2_no_point_abstention.json`。

- 12 步、360°、无目标信息的 RGB-D 初始扫描计入步数。
- 最大 500 步；前进步长 0.25 m。
- 累积地图采用 `defer_commit_until_translation`，成功平移至少 0.05 m 后才提交。
- 低层执行是 Habitat `GreedyGeodesicFollower`，只接收模型选出的 waypoint；目标坐标不进入模型或低层控制器。
- 每条轨迹保存视频；同时报告 SR/SPL@0.10 m、SR/SPL@0.25 m、SoftSPL、最终 DTG、碰撞率、路径长度与步数。
- 使用逐 episode 配对差值及 scene-cluster bootstrap 95% CI。

## 当前主机设备修订

恢复审计发现，在当前主机上让 Habitat EGL 与模型 worker 共用同一物理 GPU 会偶发读取陈旧 RGB 帧。因此本复测使用已经过行为复现验证的 split-device 启动方式：模型和 Habitat 分布在两张 GPU 上。该修订只改变设备放置，不改变模型、输入、动作、阈值或统计。

## 目录说明

- `configs/`：结果产生前冻结的预注册及运行修订。
- `scripts/`：选择构建、分片运行、烟测、完整审计和统计代码。
- `manifests/`：代码、权重、输入、远程数据及 Hugging Face 文件清单和 SHA。
- `reports/`：中文完整报告、逐实验结果表和复现审查。
- `code/`：最终发布时包含 byte-pinned 核心代码快照或其可验证副本。
- `external/`：本实验实际使用的 Stream3R 源码快照；不含权重或实验数据。

HM3D、官方 MTU3D/PTv3/ZPlusM 公共资源不重复发布；下载来源、目标路径和 SHA 会在最终复现清单中给出。原始轨迹 JSONL、视频和体积较大的审计产物仅存放在 Hugging Face 的独立 `cpl` 目录，不复制到本地或 GitHub。

> 当前文件在正式结果完成前为协议说明；最终指标、文件链接和逐项验收状态将在同目录报告中补齐。
