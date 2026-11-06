# 预注册：修正 navmesh 协议后的闭环重跑（2026-10-05）

## 授权与依据

- 用户 2026-10-05："导航修正重跑吧"。
- 依据：`bare_navmesh_offset_20261004_r1`，报告见 `reports/protocol_understanding_20261004/README_Q1_Q2_20261004_ZH.md`。
  - objectnav_hm3d_v2 是在 r 0.17 / h 1.41 / 爬升 0.10 / cell_height 0.05 的 navmesh 上生成的。983 个起点、全部 viewpoint 和测地距离都与这份 navmesh 精确吻合。
  - 这份 navmesh 正是 MTU3D 官方 `HabitatSimulator` 重新烘焙出来的那份。
  - 我们之前的 runner 用的是 HM3D 自带 navmesh（r 0.10 / h 1.5 / 爬升 0.2 / cell_height 0.2）。

## 唯一的改动：评测协议，不是方法

1. **重新烘焙 navmesh。** 建好 Simulator、载入自带 navmesh 之后，按 MTU3D 封装重新烘焙：`NavMeshSettings.set_defaults()`，再设 agent_height 1.41、agent_radius 0.17、agent_max_climb 0.10、cell_height 0.05。智能体行走、碰撞、低层路径、DTG、成功判定全部使用这份 navmesh。
2. **回合。** 全部 1000 个官方 val 回合（`selection1000.json`，sha 见 `sha256_prereg_navfix.txt`）。旧的 983 是旧 navmesh 造成的：11 个起点不可行走、6 个目标不可达。在新 navmesh 上这 17 个回合全部有效。
3. **只写记录，不写视频。**

以下全部不变：
- 策略与权重；
- 阈值：θ_D −54.21、θ_q 0.8、M1 1.25 m / −1.291、M2 −3.194；
- M5t09 记忆；
- 初始扫描 12×30°；
- 500 步上限、传感器、成功距离 0.10 m。

这些都是之前在训练侧选定的，本次不调任何参数。

代码根统一为 `staging/memory_fix_20260921/code`，原文件不修改。改动全部是运行时补丁：
- `navfix_runner_entry_v1.py`：替换 runner 的 exec 行，补丁位置均断言唯一；
- 各 arm 的 worker 入口：E1 用 `e1_worker_entry_navfix.py`，与 bare_e1 的 `worker_entry.py` 逻辑相同；head_q_dec 用 `f3_worker_entry_bare.py`；P3+M5t09 用 `p1_worker_entry.py`。后两个是从 `bare_p3mh_M5t09_half0_20261002_r1` 原样复制的。

## Arms

| arm | 内容 |
|---|---|
| E1 | 裸 MTU3D：无身份头、无规则 D、无 M1/M2（论文协议的停止） |
| head_q_dec | 身份头 + 规则 D + M1/M2（非点云栈） |
| p3mh_M5t09 | 部署方法：P3 + M5t09 |

## 指标（全部在新 navmesh 上计算）

- **标准 SR**：STOP，且 DTG < 0.10 m（habitat 官方定义）。
- **StopSR@0.25**：STOP，且 DTG ≤ 0.25 m。
- **MTU3D 口径 SR**：不要求 STOP，DTG ≤ 0.25 m。
- **其他**：标准 SPL、最终 DTG。

## 分析（预先固定）

1. 每个 arm 在 1000 个回合上报告上述指标。
2. 配对比较 head_q_dec − E1、p3mh − head_q_dec、p3mh − E1。用场景簇配对 bootstrap（10,000 次）给出 95% CI。**主要结论**为 1000 个回合上 p3mh − head_q_dec 的标准 SR 和 StopSR@0.25。
3. 同一张表在三个子集上各报一次：983 子集、half0、half1。
4. 同一 arm 新旧协议的对比：在 983 个回合上配对，只作描述。
5. 不根据结果做任何选择，全部报告。

## 有效性检查（任何一条不满足就停下诊断）

- 每个 Simulator 写一行 navmesh 审计：设置必须等于上面的值，顶点指纹必须等于离线烘焙（`navfix_expected_fp.json`）。调度器每轮检查。
- 起点吸附水平距离 ≤ 1e-4 m，由 runner 自身检查强制。
- 初始 DTG 与数据集 `info.geodesic_distance` 一致，预期 100% 在 2 cm 内。
- worker 审计不变量与之前的包相同。
- 先做冒烟测试，每个 arm 至少有 1 个回合完整跑通，才启动全量。

## 资源

- **GPU**：用 4、6、7，每卡最多 5 个任务，空闲显存至少 16 GB。GPU 5 有 habitat SIGABRT 问题，不用。
- **任务顺序**：每 4 个回合一个块，三个 arm 交替排队，ORDER_SEED 20261005。
- **磁盘**：只写记录，3 个 arm 共约 4–5 GB。启动前需要先清理磁盘，清理范围由用户确认。
