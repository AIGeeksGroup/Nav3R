# E2 `every_observation` 正式运行失败审计

> 2026-09-01 后续状态：本文件只保留第一轮 r1 的真实性失败审计。完全不复用 r1 部分记录的 clean r2 已完成 66/66，并通过链路、视频、公式和统计审计；完整结果见 `E2_EVERY_OBSERVATION_FORMAL_R2_REPORT_20260901.md`。本文件中的“待重跑”是 2026-08-31 当时的历史状态，不应再用于描述当前 E2 总状态。

## 结论先行

E2 第一轮正式运行不是一个可解释性能的实验结果，而是一个必须保留的**不完整失败运行**：冻结的 66 个 episode 中只有 48 个产生完整记录，另外 18 个缺失，也没有 `completed_at.txt`。因此不能用这 48 条计算或报告 `every_observation` 相对 v187 的 SR、SPL 或 SoftSPL。

失败点是 selection index 43 在第一次在线决策前没有任何通过质量门控的 ZPlusM/PTv3 点缓存。随后对同一 identity 做了预注册的独立进程复现：`every_observation` 与原 v187 的 `defer_commit_until_translation` 都完成了 11/11 次初始点云更新并进入第一次导航动作。这排除了“样本本身无效”“`every_observation` 在该样本首决策处必然失败”和“隔离运行下 ZPlusM→PTv3 链路持续断开”三种解释。

目前尚不能在“长进程/CUDA 或 provider 状态累积”“瞬时资源压力或显存碎片”“非确定性重建质量离群”之间继续区分。下一步必须在干净 GPU 窗口下，使用原封不动的 66-episode 协议完整重跑；不得用 48 条部分结果替代，也不得放宽点云质量门控。

## 1. 原正式协议

- 实验目的：只把 v187 的地图提交 schedule 从 `defer_commit_until_translation` 改成 `every_observation`。
- 固定 selection：66 episode、14 scenes，selection SHA256 为 `54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b`。
- 固定模型：v182 seed123 adapter + v183 active-class-safe 仲裁 + 同一个冻结 ObjectNav task adapter。
- 固定导航：500 步、12 步无目标初始扫描、Habitat GreedyGeodesicFollower；不向策略或低层控制器传入目标坐标。
- 失败策略：66 个 identity 必须各有一条有效记录和视频；失败不替换、不删样本。

## 2. 正式运行实际状态

| 项目 | 结果 |
|---|---:|
| 预注册 episode | 66 |
| 完整记录 | 48 |
| 缺失记录 | 18 |
| JSONL 文件 | 4 |
| 视频 | 50 |
| 完成标记 | 无 |
| 允许性能解释 | 否 |

缺失 selection index 为：`43–49` 和 `55–65`。50 个视频中有 48 个对应完整记录，另外两段是进程中止时保留下来的部分视频：

- index 43 / identity prefix `02e111f1dc`
- index 55 / identity prefix `d2910772d7`

第一处显式错误发生在 index 43：

```text
RuntimeError: worker error: {'type': 'error', 'error_type': 'RuntimeError',
'error': 'ZPlusM/PTv3 has no quality-gated point cache before a navigation
decision: no accepted reconstruction', 'goal_coordinates_used': False}
```

失败 episode 为 HM3D scene `5cdEh9F2hJL`、episode `4`、类别 `tv_monitor`，完整 identity 为 `02e111f1dc3f44b04dafc49c0324b51eb48ddaba80e9b01c06b9e30f61eeb9e5`。

## 3. 隔离复现实验

### 3.1 为什么要做

隔离复现只回答一个问题：同一失败 identity 在新进程中，是否能够完成 12 步初始扫描并进入首个在线决策。它不是导航性能实验，13 步的轨迹不能用于计算 SR/SPL。

固定两臂顺序：

1. `every_observation`
2. `defer_commit_until_translation`

两臂均使用同一个 identity、同一模型权重、同一点云质量门控，并在 GPU2 worker / GPU7 Habitat renderer 上串行执行。

### 3.2 r1 基础设施失败

r1 在模型初始化前被正式 runner 的 500 步严格检查拒绝：`strict MTU3D/ObjectNav alignment requires 500 maximum steps`。这没有产生 ZPlusM、PTv3、MTU3D 或 Habitat 结果，因此只记为基础设施失败，不作机制解释。

### 3.3 r2 有界修订

r2 使用独立 staging，新增一个只允许“ObjectNav val + nav3r correct + selection 43 + 13 步 + 12 步初始扫描”的 fail-closed 短诊断开关。正式 v187/E1/E2 代码、权重、数据、质量门控和 schedule 均未改。

| 检查项 | `every_observation` | `defer_commit_until_translation` |
|---|---:|---:|
| 完整记录 | 1/1 | 1/1 |
| 运行步数 | 13 | 13 |
| 决策数 | 1 | 1 |
| 初始几何请求 | 11 | 11 |
| 接受的 ZPlusM 更新 | 11 | 11 |
| 拒绝更新 | 0 | 0 |
| 跳过更新 | 0 | 0 |
| 首个导航动作 | TURN_LEFT | TURN_RIGHT |
| 最终可信体素 | 82,221 | 82,687 |
| 使用目标坐标 | 否 | 否 |

首动作不同只说明两次独立 CUDA 运行不是逐位确定性的；短诊断没有预注册动作一致性，也不用于比较导航性能。关键证据是两臂都建立了充足的质量门控缓存并进入首个动作。

## 4. 能排除和不能排除的原因

### 已排除

- 固定 HM3D identity 确定性无效；
- `every_observation` 对该 identity 确定性无法建立初始缓存；
- 隔离进程中的 ZPlusM→PTv3→MTU3D 链路持续断开；
- 目标坐标泄漏导致异常。

### 尚不能区分

- 长进程中的 CUDA、重建 provider 或缓存状态累积；
- 运行期间的瞬时资源压力、显存分配失败或碎片；
- ZPlusM 质量门控的非确定性离群。

审计时 GPU4–7 都没有形成适合原协议的干净窗口。这个事实只解释“为什么没有立刻重跑”，不能反向证明正式失败一定由资源竞争造成。

## 5. 后续执行约束

1. 等待干净 GPU 窗口，按原 66 episode、原 500 步、原两波分片协议从头重跑。
2. 不拼接第一轮的 48 条记录，不替换 18 个缺失 identity。
3. 不放宽重建质量门控，不按失败样本定制补丁。
4. 不把每个 episode 重启 worker 当作默认修复；若以后要比较进程隔离策略，必须另行预注册并设配对对照。
5. 新的完整运行只有在 66/66、视频 66/66、链路审计和公式重算全部通过后，才计算 E2 性能结果。

## 6. 可审计文件

- 机器可读失败审计：`results/e2_runtime_failure_audit_20260831.json`
- 正式不完整运行逐文件清单：`remote_assets/manifests/e2_every_observation_formal_incomplete_r1_inventory.json`
- 隔离复现逐文件清单：`remote_assets/manifests/e2_failure_identity_isolated_reproduction_r2_inventory.json`
- 隔离复现预注册：`configs/e2_failure_identity_isolated_reproduction_preregistration_20260831.json`
- r2 修订说明：`configs/e2_failure_identity_isolated_reproduction_amendment_r1_20260831.json`
- 诊断分析器 SHA256：`fdb37e1247e9ef577fef60fe4caab8bea25280bcdd89a331c305fb3678cd4e90`
- r2 Python staging SHA256：`926633c7ece86a66e727cbad5d519439478a4817ca7f5659970473697a274b2d`
- r2 shell staging SHA256：`7b2d8458d4966c86df1cc687cec2880d7212ce667f32561c25e5610b1e6f9060`
