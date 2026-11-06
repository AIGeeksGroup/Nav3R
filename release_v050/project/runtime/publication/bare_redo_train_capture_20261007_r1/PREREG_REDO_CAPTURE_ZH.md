# 预注册：重做训练侧 —— train600 采集（2026-10-07）

## 授权

用户 2026-10-07 的指示：

- 训练侧和理解侧都要重做，并且要与之前的审阅和各方代码核对，确保无误；训练侧重做完之后再重跑导航闭环。
- 采用通用确认规则，参数只在 train 上选。
- 机制 B 采用 B-a + B-b 两项修复。
- 选参指标用标准 SR@0.10。
- 确认规则只有在 CI 下界 > 0 时才采纳。
- M5 只用 train TA 门决定是否采纳。
- 不保存无关文件。

总方案见 `reports/redo_20261007/PLAN_REDO_ZH.md`。

## 本阶段：一次 bare 驱动的 train600 采集，为全部训练侧流水线提供数据

### 回合

- 使用 `selection_train600.json`，内容就是原 `bare_onpolicy_capture_train600_r3_20260918/selection_used.json`。
- 共 600 个 train 回合，145 个场景，S2 切分不变。
- 采集前的 preflight 结果见 `preflight/preflight_train600_v1.json`：在重新烘焙的 navmesh 上检查起点吸附（≤ 1e-4 m）、可行走性、到全部视点的测地距离是否有限，并与数据集的测地距离对比；同时记录每个场景的指纹。
- 只要有回合不满足 runner 的要求，就停下来诊断，不会悄悄剔除。

### 协议

由 runner 入口 `redo_runner_entry_v1.py` 实现，sha 见 `sha256_prereg_redo_capture.txt`。

- **depthspin 的全部修正**：深度裁剪平面恢复默认值、占据图把 > 5 m 的深度截为 5 m、每次决策前做 12×30° 扫描、navmesh 按 r 0.17 / h 1.41 / climb 0.10 / cell 0.05 重新烘焙。
- **BFIX-a**：失败物体回退时，只把落在失败或被否决目标 1.0 m 以内的 raw 物体选择改投 frontier。
- **BFIX-b**：物体目标不受 `maximum_waypoint_actions` 限制。
- **CONF**：确认规则钩子固定为 **C0**，即连续两次物体目标相距 ≤ 1.0 m，和原来一样。
  - C0 是最严格的规则，所以之后可以对任何更宽松的变体（R/B/O/H/I）做离线精确反事实。
- **TEACH**：每个决策写一条教师标签，测地距离在重新烘焙的 navmesh 上计算，规则与原采集相同（物体 1.0 m，吸附 1.0 m）。
- **REC**：
  - `depth_range_m` 改记为 [0.01, 1000]；
  - 非有限值一律写成 null；
  - 记录中写入各组件的 sha。

### 策略

- `nav3r_zplusm_mtu3d`，v182b 写入关闭。逐决策断言输出与 bare MTU3D 完全一致，所以轨迹就是 E1 的轨迹。
- 记忆配置为 LRU 131,072、percentile 5、uniform 超上限、recon_fix aspect。
- 不使用 M1/M2，也不加 head。

### 每个决策的输出

由 worker 入口 `redo_capture_worker_entry_v1.py` 写出：

- `clouds/inflow_*.npz`：地图合并的输入，以及地图的 sha、step、count，供任意记忆策略做精确回放。
- `clouds/head_*.npz`：精简的身份头缓存，包括 MTU3D query 特征（fp16，和原训练相同）、query_locs、mask、基线 logits。
- `teacher_labels.jsonl`、记录、各类审计。

### 有效性检查（任一不满足就停下诊断）

- navmesh 审计的设置与指纹都等于 preflight 的值。
- 深度审计读回的 near ≤ 0.0101、far ≥ 999。
- 每个决策的 worker 审计都满足：
  - bare 的 ground 和 decision 与 native 完全一致；
  - 写入确实关闭；
  - 冻结参数的版本没有变化；
  - 没有梯度。
- 每个决策都有对应的 head 缓存文件。
- 扫描结构通过 `depthspin_validate_v1` 的检查，并扩展到 BFIX 和确认规则字段。
- M0 replay 与地图 sha 逐决策一致，在下游 replay 阶段检查。
- 冒烟测试：先跑 2 个回合并全部通过，才启动全量。

### 资源与存储

- 只用 GPU 4/6/7，按实时显存预算调度。
- 只写记录、inflow 和精简缓存，预计约 20–25 GB。不写视频，交换文件放在 /dev/shm。

### 下游（各自另行预注册或在 PLAN 中固定）

- GT 回放 v2；
- 确认规则和 M1/M2 的选择，在 train600 去掉 S2 confirmation 的约 502 个回合上选，在 98 个回合上报告；
- 身份头和 θ_D；
- S1、verifier、Platt 和 θ_q；
- M5 选择。
