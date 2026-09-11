# 论文逻辑映射

| 逻辑环节 | 论文主张 | 已有证据 | 缺口 | 对应补实验 |
|---|---|---|---|---|
| 感知输入 | ZPlusM 持续重建提供高质量实时点云 | v187/v189/v191 更新接受率与状态审计 | commit schedule 贡献未隔离 | E2 |
| 三维表征 | 冻结 PTv3 保留候选局部几何 token | v182 离线、v189 PTv3-zero/raw/扰动 | 无新增训练消融需求 | 复用既有证据 |
| 安全融合 | v183 arbiter 约束 object/frontier 类别漂移 | exact-null 与机制日志 | 无 removal | E1 |
| 闭环性能 | Nav3R 优于 frozen MTU3D 与 Raw RGB-D | v191 320 条新 episode | 0.25 m 未显式要求 STOP | E0 |
| 在线可行性 | 方法可在 H100 上闭环运行 | raw worker/roundtrip/runtime | 缺峰值内存与分层延迟 | E0 + E3 |
| 复现性 | 代码、轨迹、视频和权重可追溯 | 已有发布包和远程资产 | 大资产未集中成一套清单 | 最终远程镜像与 manifest |
