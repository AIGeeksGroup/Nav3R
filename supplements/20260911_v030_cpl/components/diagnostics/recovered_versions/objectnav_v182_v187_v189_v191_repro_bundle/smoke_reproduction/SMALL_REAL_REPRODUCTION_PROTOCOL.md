# V182 / V187 / V189 / V191 远程真实小样本复现协议

日期：2026-08-31  
用途：在发布订正前，用原始 H100 环境重新执行真实 Habitat 闭环，确认四个历史版本的代码、权重、selection、控制变量、记录与视频链路仍可运行。

## 1. 判定边界

本轮是执行与 provenance smoke，不是小样本性能检验。每组只有 2 个 episode，因此：

- SR、SPL、SoftSPL、DTG 全部如实记录；
- 不以 correct 是否高于 baseline 作为通过条件；
- 通过条件只包含：真实 Habitat episode 完整结束、条件间身份严格配对、正式权重 SHA 一致、控制模式符合声明、chain audit 通过、video audit 通过且每条轨迹都有视频；
- 历史论文数值仍由 V182 三种子 held-out-train、V187 66 episode、V189 66-episode 因果面板和 V191 fresh320/full386 正式实验承担。

## 2. 实际执行矩阵

| 版本 | selection / episode | 条件 | 轨迹数 | GPU |
|---|---|---|---:|---|
| V182 | official HM3D train / held-out-train 缓存 | 2 个优化步的 layer3→4 gate 架构、数据、冻结与 PTv3-zero smoke | 离线 smoke | 7 |
| V187 | identity-fresh66，indices 0,1 | baseline、correct | 4 | 4 |
| V189 | identity-fresh66，indices 34,35 | baseline、correct、PTv3 前坐标打乱、PTv3-zero、wrong-scene-1 | 10 | 6 |
| V191 | fresh320，indices 60,61 | baseline、correct、raw RGB-D PTv3 | 6 | 7 |

V187/V189/V191 的 correct/controls 均冻结并加载同一个 V182 seed123 adapter：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

所选 index 与 GPU 的对应关系严格复用原正式 launcher 的 shard 映射：V187 的 0–8 属于 GPU4，V189 的 34–49 属于 GPU6，V191 的 slot3（60–79）属于 GPU7。V187 最多并行 2 个条件，V189 最多并行 4 个条件，V191 按原 slot 内条件顺序串行；避免首轮跨版本同时启动 10 个 Habitat 进程造成的无效 C++ abort，同时不改变任何模型或实验参数。

## 3. 与历史版本的对应关系

- V182 使用历史 `launch_objectnav_v182_layer34_gate_smoke_h100.sh`，重跑其真实 official-HM3D-train 两步离线 smoke。一次额外尝试表明，V182 时代的旧 two-scene 在线 pilot 会命中“首次导航决策前没有 accepted reconstruction”的已知缺陷；该未通过尝试原样保留，但不把 V187 才修复的在线职责错误归给 V182 的离线主张。
- V187 使用字节级恢复的正式 `run_mtu3d_objectnav_ab.py`，并保持 active-class-safe 与 `defer_commit_until_translation`。
- V189 重新执行继承的 baseline/correct 参考臂与三个最有诊断性的正式控制；它不是替代原 7×66 全面板。
- V191 使用与 V187 identity 不重叠的 fresh320 selection，重跑 baseline/correct/raw RGB-D 三个正式条件的小子集。

## 4. 输出边界

远程原始记录和视频保留在：

```text
runtime/publication/recovery_v182_v191_20260831/smoke_reproduction/
```

GitHub 订正目录只收录启动/汇总脚本、预注册、哈希、轻量审计和视频索引；模型权重、原始 JSONL、视频及 HM3D 数据不复制到本机，也不进入 Git。
