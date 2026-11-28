# bare_redo_train_capture_pts2_20261008_r1 —— 采集端改进 PTS2（构建 + 冒烟；全量未启动）

> **生产版本是 v1_1**，即开启远带一致性过滤的版本，见文末 §8。v1 文件保留不改；§1–§7 描述的是 v1 及其冒烟。

- 授权：用户 2026-10-08 批准"改采集端"，属于方法改动。
- 范围：`build-pts2`。只在本包内写文件，旧文件只读，所有文件 LF 换行。
- 预注册草案：`PREREG_PTS2_CAPTURE_ZH.md`，含动机、改动和检查。

## 1. 改动

全部是运行时锚点补丁，代码根 `staging/memory_fix_20260921/code` 不变（worker sha a7c52c11 / runner sha 6fdfde07），每个锚点都断言恰好出现一次。

| # | 改动 | 实现 | 锚点 |
|---|---|---|---|
| 1 | spin 帧与原地转向帧提交入图 | 不打补丁：调度器设 `OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=every_observation`，这是现有 CLI 选项，也是 eval 脚本默认值；旧采集用的是 `defer_commit_until_translation`。runner 逐回合断言该值并记入 `nav3r_protocol.pts2` | runner：`if int(args.initial_scan_turns) != NAV3R_SPIN_TURNS or abs(`（前插断言）、`"bfix_b": ...`（记录） |
| 2 | 合并深度窗口 5 → 10 m | worker 补丁 P-DEPTH：只把合并掩码改为 (0.05, `NAV3R_PTS2_MERGE_MAX_DEPTH_M`)。标定、残差门、尺度匹配和 valid-depth 预检保持 (0.05, 5.0)，所以接受/拒绝与部署一致。默认 5.0，即原行为 | `class CumulativeZPlusM:`（模块级开关）、`        flat_camera = points_camera.reshape(-1, 3)`（前插掩码 + band 统计）、`        valid = finite.reshape(-1)` → `_nav3r_merge_valid`、`"window_points": ...`（返回 `pts2_merge_band`） |
| 3 | 记忆 | 不变：LRU 131072 @ 0.03 m，写入关闭 | — |
| 4a | 只记已提交的 inflow | P-TX：snapshot / rollback 事务日志，与 UND U-TX 相同（函数逐字拷入 `pts2_support.py`），并写 `inflowtx_*` 旁车文件 | `        previous_points = cumulative.points`、`except Exception as error: cumulative.points = previous_points`、inflow 写出前的 `if fusion_active ...` |
| 4b | 每次合并的 `scan_index` | P-REQ：作为 buffer 第 6 元素，写入 inflow 键 `update_scan_index` | 请求处理 `geometry_update_requested = ...`、redo inflow 追加行、`update_counts=` |
| 4c | 审计来源 | P-AUD：审计行带 `pts2={merge_max_depth_m, tx_sidecar, inflow_scan_index}`，调度器审计会检查 | redo 审计行末尾 |

**未改动部分**
- 占据图：> 5 m 截为 5.0。
- PTv3 预处理：`max_range_m` 12.0（worker 第 5187 行）、percentile 5、uniform。
- MTU3D 的输入。
- BFIX a+b、C0、TEACH、REC、depthspin。
- selection_train600：sha e05920a8，与旧包逐字节相同（`cmp`）。

**仍不入图的帧**（逐帧依据见 §3b）：
- 初始扫描第 0 帧：窗口为 2，无法单独重建；
- 首个导航迭代的帧：与第 0 帧同位姿，规则 `first_navigation_iteration_uses_initial_scan_map`，每回合 1 帧；
- 重复位姿帧；
- 被质量门拒绝的帧。

## 2. 文件

| 文件 | 说明 |
|---|---|
| `pts2_capture_worker_entry_v1.py` | worker 入口：redo worker 入口逐字代码 + PTS2 块。干跑打补丁后的 worker sha b240eb74 |
| `pts2_runner_entry_v1.py` | runner 入口：redo runner 入口逐字代码 + PTS2 块。干跑打补丁后的 runner sha 4062ffe4；与旧包 `patched_runner_dryrun_C0_v2.py` 只差 2 处（7 行 diff） |
| `pts2_support.py` | 逐字拷贝的 TX 函数、`band_stats`、`camera_depth` |
| `run_pts2_capture_v1.py` | 调度器 = `run_redo_capture_v1.py` + 断言过的替换（生成器 `build_pts2_scheduler_v1.py`） |
| `build_pts2_entries_v1.py` | 两个入口的生成器（会校验旧入口 sha） |
| `pts2_capture_validate_v1.py` | 旧验证器全部检查 + PTS2 检查（见预注册 B/C） |
| `compare_old_identity_v1.py` | 检查 A：与旧采集同 identity 的轨迹恒等，分两层（轨迹精确 / 数值底噪） |
| `m0_replay_check_pts2_v1.py` | 检查 D：严格 M0 回放，逐决策比对 sha |
| `redo_rerun_determinism_v1.py` | 旧包自身两次运行（smoke_cap_g4 vs 生产 chunk）的数值底噪 |
| `old_capture_profile_v2.py` | 旧采集只读画像，按产生帧的动作归类。v1 归类有误，弃用 |
| `setup_pts2_v1.sh` | 拷入不变输入、setup、两次干跑、隔离检查 |
| `arms_pts2_capture.json`、`package_config.json` | arm 与配置（setup 生成；`pts2={schedule: every_observation, merge_max_depth_m: 10.0}`） |
| `analysis/` | 画像、冒烟验证、恒等比较、M0 回放、底噪、磁盘占用 |

（sha 见 `sha256_pts2_build.txt`）

## 3. 冒烟结果（8 个 train600 回合，GPU 6/7，2026-10-08 08:59–09:36 UTC）

| 分片 | 回合索引 | setup |
|---|---|---|
| a | 446、88 | smoke1：`pts2_support` 早期 band 结构，无子带和比例字段 |
| b | 253、394 | smoke1 |
| c | 0、300 | smoke2：pts2_support sha 866557dd。0 和 300 是旧包自己跑过两次的 identity |
| d | 48、309 | smoke2；大场景，225 / 212 m² |

另有两次中止：
- 一次误投到 GPU 4：启动时空闲只有 13.7 GB，低于 14 GB 规则，约 1.5 分钟内已 kill；
- 一次为扩展诊断主动 kill。
两个目录都已删除。

所有输出在 `analysis/smoke_all_*`、`analysis/smoke_cd_*`；调度器审计 72 行全部通过。

### (a) 轨迹恒等：`compare_old_identity_v1.py`，8/8 通过

精确相等的项：
- 记录：steps、final_dtg_m、success、SPL、path_length 等；
- 逐动作：phase、action、位移、DTG、占据图更新；
- 每个决策的全部离散字段：原因、object/frontier、所选索引、候选数、确认计数、恢复标志、决策输入结构、frontier 数。

目标坐标最大差 ≤ 4.8e-7 m；8 个回合的步数、成败、最终 DTG 与旧记录完全相同。

**数值层不是逐位相同**：56/56 个头缓存 argmax 一致，但 0/56 逐位相同。

旧包自己同协议的两次运行（`redo_rerun_determinism_v1.py`）情况相同：
- 18/18 个头 argmax 一致、0/18 逐位相同；
- ground logit 差最大 7.0e-4，qfeat 差 1 个 fp16 ulp。

PTS2 与旧包相比：
- ground logit 差：7/8 回合 ≤ 1.3e-3，bdde3fd12f 为 1.5e-2（候选框差 1.2 mm）；
- decision logit 差 ≤ 1.4e-4。

原因是 MTU3D 自身的 GPU 数值不确定性。它的 baseline 前向只读 MTU3D batch（`model.pq3d_stage2(official_world_batch)`），与 ZPlusM 地图无数据通路；而且决策 0 的差在任何地图差异出现之前就已存在。

### (b) 合并数：`pts2_capture_validate_v1.py` ok，`m0_replay_check_pts2_v1.py` ok

逐帧按产生动作归类：

| 帧来源 | 帧 | 合并 | 门拒绝 | 重复位姿 | 深度不足 |
|---|---|---|---|---|---|
| spin 转向 | 576 | 521（90.5%） | 26 | 25 | 4 |
| 原地转向 | 424 | 344（81%） | 6 | 73 | 1 |
| 前进 | 520 | 503 | 2 | 13 | 2 |
| 初始扫描 | 96 | 83 | 4 | — | 1（另有第 0 帧 8 帧不请求） |

**合并数增长**
- 导航阶段成功合并：旧 503 → 新 1368，×2.72。
- 每个决策的合并数：旧约 10.5 → 新 25.7（p50 26，最大 52）。
- 按旧采集 600 回合画像，预计全量 ×2.48，约 29 次/决策。
- 已无仅推进状态的更新。

**inflow 与轨迹的对应**
- inflow 中 `scan_index` 的多重集与记录里已接受的提交逐步精确相等。
- 旁车：1476 个事务，38 个回滚，其中 1 个是合并后被预检拒绝的合并，已进旁车。

**M0 回放**：56/56 个决策 sha、step、count 全部一致，0 次回滚，共 1438 次合并。

### (c) 质量

**门判定与旧采集逐帧相同**：a/b 四个回合，旧采集"仅推进状态"时的门判定与新采集的提交判定，通过/拒绝计数完全一致（83/27、142/1、93/4、132/0），重建统计逐帧相同。也就是说，提交不改变 ZPlusM 的重建。

度量深度误差（逐更新中位数的中位数）：

| 帧来源 | 误差 |
|---|---|
| spin | 1.07 cm |
| 原地转向 | 1.36 cm |
| 前进 | 1.41 cm |
| 初始扫描 | 1.20 cm |

旧 600 回合画像：spin 1.23 cm、前进 1.51 cm。spin 帧不比前进帧差。

**远带 5–10 m 精度明显较低**（c/d，按像素加权，`band_acc`）：

| 指标 | 近带（< 5 m） | 远带 5–10 m | 远带中 7–10 m |
|---|---|---|---|
| 占合并像素比例 | — | 3.9% | — |
| \|标定深度 − 传感器\| ≤ 0.10 m | 88% | 33% | — |
| ≤ 0.25 m | 97% | 62% | 46% |
| 相对误差 ≤ 5% | 87% | 70% | — |
| 相对误差 ≤ 10% | 95% | 85% | 81% |

**inflow 点的相机深度**（按体素去重后）：
- 16.0% 的点超过 5 m；
- 0.27% 超过 10 m（标定外推越界），最远 20.1 m。

`mask_superset` 恒为真，band 无 error。

### (d) M0 记忆时域（`m0_horizon_compare_v1.py`，同 identity 旧/新对比，决策 ≥ 1 的中位数）

| | 地图点数 | 保留的不同合并数 | 当前区间点占比 | 区间合并数 | 处于上限的决策比例 |
|---|---|---|---|---|---|
| 旧 | 131,072 | 18 | 47% | 10 | 73% |
| 新 | 131,072 | 18 | **100%** | 27.5 | 85% |

在 LRU 131k 下，新调度的 M0 地图在决策时**只剩**自上个决策以来的视角，主要是 12 视角 spin 加最近路径；前一个区间的内容被完全驱逐。采集本身与记忆策略无关，inflow 可以精确回放任意策略，但下游 M5 必须在新 inflow 上重选（见 §6）。

### (e) 运行时间与存储

**运行时间**
- 8 回合合计：旧 2424 s → 新 2798 s（+15%）。负载不同：旧采集每卡约 10 个作业，冒烟每卡 2 个加其他用户。
- 分解：ZPlusM 重建时间和决策往返时间不变；worker 其余时间每多一次合并约增加 0.4–0.5 s CPU，包括 `_merge` 的 np.unique 与预检。

**存储**
- inflow：旧 104.6 MB → 新 281.8 MB（×2.69），每个决策约 5.0 MB（旧约 1.9 MB）。
- 旁车：每回合 20–44 KB。
- 头缓存和记录的大小与旧相同，记录约 0.8 MB/回合。

## 4. 全量估计（600 回合，未启动）

- **计算**：旧采集合计 80.8 job-h（`runtime_seconds` 之和），GPU 4/6/7、上限 10 时墙钟 5.8 h。新采集每回合多约 149 次合并 × 0.45 s ≈ +67 s（+14%），约 92 job-h，考虑负载放大约 95–100 job-h，墙钟约 6–7 h。每个作业的显存预算不变（12.5 GB）。
- **存储**：inflow 约 11.35 GB × 2.7 ≈ 31 GB（区间 28–36 GB），加头缓存 0.83、记录约 1.0、旁车约 0.02，合计约 33 GB（区间 30–38 GB），旧采集为 13.1 GB。项目当前 607 GiB（`analysis/project_du_20261008.txt`），采完约 640 GiB。下游 S1 prepare 的临时云与 PTv3 输入有关，上限 131k 点，仍约 27 GB，用后删除。

## 5. 生产顺序（由主控执行）

1. 冻结最终 `PREREG_PTS2_CAPTURE_ZH.md`（加最终版补遗并写 sha 文件）。
2. `bash setup_pts2_v1.sh final`：重新写入 `package_config` 的 sha，包含 prereg；跑两次干跑。
3. 可选：再跑 1 个冒烟。
4. 播种 `other_hist`（可从旧包 `scheduler_status.json` 拷入本包），然后执行：

```
(setsid nohup $PY run_pts2_capture_v1.py schedule --arms cap_pts2 > scheduler.log 2>&1 < /dev/null &)
```

5. 完成后：

```
pts2_capture_validate_v1.py --json analysis/validate_full_v1.json
compare_old_identity_v1.py 'runs/cap_pts2_chunk*/rollout/records_*.jsonl' --json analysis/identity_full_v1.json
m0_replay_check_pts2_v1.py 'runs/cap_pts2_chunk*' --json analysis/m0_full_v1.json
```

## 6. 下游计划（各自另行预注册，参数只在 train 上定）

1. **M0/M5 replay**：P-TX inflow 用 `p1v2_common.apply_inflow` 回放已验证精确，无需回滚启发式。下游包里写死的 `CAP` 路径要改指向本包。**主控已决定**：M5 在新采集上重选时，网格加入 262k 上限和保护变体，写进以后的 M5 预注册。原因见 §3(d)：M0 时域已坍缩到当前区间。
2. **GT 与标签**：轨迹恒等，复用 `bare_redo_gt_train_20261007_r1`，逐决策断言 step 和位姿相等。教师标签由本采集重新写出，应与旧标签一致，需比对。
3. **S1**：prepare，使用新 inflow 与部署预处理；finetune 带门：新 S1 ≥ 旧 S1 且 ≥ R2-init。
4. rows。
5. **verifier v3**：S1 类别直方图、几何、与 MTU3D 的重叠、时间证据；target 与 readout 对齐；θ 交叉拟合。
6. 在 train 上为 E1+P1 选 θ。
7. M5 重选。
8. 闭环需要用户批准。**部署侧也必须采用同样的采集端设置**（`every_observation` + 合并深度），否则训练与部署不一致；现有 `bare_redo_closedloop_e1p1_20261008_r1` 仍是 `defer_commit` / 5 m。

## 7. 待决

1. **远带精度**：5–10 m 只有 62% 的像素在 0.25 m 以内（近带 97%），却占 inflow 点的 16%。三个选项：
   - 按批准保持 10 m；
   - 10 m 加只作用于远带的传感器一致性过滤，例如 \|标定 − 传感器\| ≤ max(0.10 m, 5%·d)，约保留 70% 的远带像素，需批准，改动约 5 行，默认关闭；
   - 改为 7 m。
2. **记忆**：M0 时域坍缩（§3(d)），M5 网格要扩展；部署须同步采用新的采集端设置。
3. **全量恒等检查的判定规则**：MTU3D 不逐位确定，以往复跑约 1/455 回合分叉。建议：轨迹层必须精确相等；若有分叉，确认首个分叉决策是近平局，记录为数值不确定性，并对该回合重导 GT，不悄悄剔除。
4. 每回合 1 帧（初始朝向）仍不入图，接受与否。

## 8. v1_1（主控 2026-10-08 决定；生产版本）

### 改动

- 保留 10 m 合并窗口，开启远带传感器一致性过滤，作为新的版本化补丁 P-FAR。
- 远带像素指传感器深度 d ∈ [5.0, 10.0) m。只有满足 |标定深度 − d| ≤ max(0.10 m, 0.05·d) 的远带像素才合并。在 [5, 10) m 内 0.05·d ≥ 0.25 m，所以 0.10 m 那一项实际不起作用，规则等价于相对误差 ≤ 5%。
- 近带像素与所有门判定不变。
- 每次被接受的更新在 `pts2_merge_band.far_filter` 里记录 {rule, n_far_candidates, n_far_consistent, n_far_kept, n_far_dropped}；band 统计按实际合并的掩码计算。审计行的 pts2 字段增加 far_filter。

### 文件（全部新建，由 `build_pts2_v1_1.py` 从 sha 固定的 v1 文件生成）

| 文件 | 说明 |
|---|---|
| `pts2_capture_worker_entry_v1_1.py` | 干跑打补丁后的 worker sha a4bcd144；与 v1 打补丁结果的 diff 只有 P-FAR 的 13 行 |
| `run_pts2_capture_v1_1.py` | 读 `package_config_v1_1.json`；PTS2 / 审计带 far_filter；PKG_FILES 指向 worker v1_1 与预注册 v1_1。**修正**：审计只检查由本调度器版本启动的 run 目录（看 `launch.json` 的 scheduler 字段），否则 runs/ 里 v1 冒烟目录的审计行（没有 far_filter）会让生产调度在第一轮审计就停下。冒烟时用的是修正前的 sha c809ed3a，两者只差这一处 |
| `pts2_capture_validate_v1_1.py` | 增加 far_filter 一致性检查与汇总 |
| `arms_pts2_capture_v1_1.json`、`setup_pts2_v1_1.sh`、`package_config_v1_1.json` | arm、setup、配置 |
| `PREREG_PTS2_CAPTURE_V1_1_ZH.md` | 草案 v1_1，写入主控决定：远带过滤、M5 网格、恒等判定规则、初始朝向帧保持现状 |

runner 不变（`pts2_runner_entry_v1.py`，打补丁结果 4062ffe4），`pts2_support.py` 不变。

### v1_1 冒烟（回合 48、309，GPU 7 单作业顺序跑，09:50–10:03 UTC，`analysis/smoke_v11_e_*`）

- **轨迹恒等 2/2**：轨迹层全部精确相等；目标坐标差 ≤ 1.2e-7 m；argmax 14/14；ground logit 差 ≤ 1.9e-4。
- **M0 回放**：14/14 个决策 sha 一致，0 次回滚，395 次合并。验证器 ok；平均每个决策 28.2 次合并。
- **近带与 v1 冒烟完全相同**：同两个回合的近带像素都是 56,298,206，各项比例也相同。这说明过滤不碰近带，且 ZPlusM 重建逐帧可复现。

远带过滤前后对比（回合 48、309，像素加权；"过滤前"取 v1 冒烟 d 分片）：

| 指标 | 过滤前（v1） | 过滤后（v1_1） |
|---|---|---|
| 远带候选 → 保留 | 418,934 | 265,121（**63.3%**，丢弃 153,813） |
| 远带 ≤ 0.25 m | 60.2% | **95.1%** |
| 远带 ≤ 0.10 m | 32.3% | 51.0% |
| 远带相对误差 ≤ 10% | 79.9% | **100%** |
| 7–10 m ≤ 0.25 m | 29.3% | 76.4% |
| 近带 ≤ 0.25 m / 相对误差 ≤ 10% | 97.6% / 94.7% | 不变 |
| inflow 点 > 5 m | 6.7% | 4.3% |
| inflow 点 > 10 m（越界） | 0.35% | 0.06% |

### 存储与成本

与 §4 相同量级。远带点减少后，inflow 约小几个百分点，全量估计仍约 30–35 GB、95–100 job-h。

### 生产

由主控在 e1p1 闭环结束后执行：
1. 冻结 `PREREG_PTS2_CAPTURE_V1_1_ZH.md`；
2. `bash setup_pts2_v1_1.sh final`；
3. 启动：

```
run_pts2_capture_v1_1.py schedule --arms cap_pts2
```

4. 完成后运行 `pts2_capture_validate_v1_1.py`、`compare_old_identity_v1.py`、`m0_replay_check_pts2_v1.py`。
