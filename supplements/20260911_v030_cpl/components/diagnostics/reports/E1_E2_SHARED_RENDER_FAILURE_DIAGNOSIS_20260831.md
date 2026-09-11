# E1/E2 首轮正式调度失败诊断（2026-08-31）

## 结论

首轮正式运行不能作为 E1/E2 效果证据。问题发生在导航结果形成之前：8 条并发流水线共用物理 GPU7 作为 Habitat 渲染设备，7 条流水线在第一次需要点云决策时均没有形成任何通过质量门的重建缓存。此前 E1、E2 各自的隔离 split-device 烟测均已通过，因此当前证据指向渲染资源过度共享，而不是 removal 的真实性能失败。

## 保留的失败证据

- E1：`results/e1_no_v183_formal_recovered_runtime_r1`
- E2：`results/e2_every_observation_formal_recovered_runtime_r1`
- 共同错误：`ZPlusM/PTv3 has no quality-gated point cache before a navigation decision: no accepted reconstruction`
- E1 四条 shard 均失败；E2 三条 shard 失败，一条 shard 在停止前写入 2 条完整 episode。
- 两个目录都永久保留，禁止混入后续正式结果，也不删除失败日志或局部视频。

## 修复边界

只改变 GPU 拓扑：每条并发流水线使用唯一的 Habitat 渲染 GPU，并保证同一流水线的 MTU3D/PTv3 worker 与 renderer 不在同一物理 GPU。选择、模型、权重、数据、处理定义、导航参数、阈值和统计分析全部保持不变。E1 与 E2 不再同时正式运行，以保证全机任一时刻最多四个、且每张卡恰好一个 Habitat renderer。

正式重跑前必须先执行四并发单 episode 资源烟测；四条都通过点云接纳、链路和视频审计后才能启动正式面板。
