# 预注册（草案 v1_1）：采集端改进 PTS2 —— 点云地图保留更多所见内容的 train600 重采集（2026-10-08）

状态：**草案 v1_1**，取代 v1 草案 `PREREG_PTS2_CAPTURE_ZH.md`（v1 文件保留，不改）。

- 本版纳入主控 2026-10-08 对 v1 待决项的决定，见文末"v1_1 决定"。
- 对应代码：`pts2_capture_worker_entry_v1_1.py`、`run_pts2_capture_v1_1.py`、`pts2_capture_validate_v1_1.py`、`package_config_v1_1.json`。
- 冒烟结果见 `README_ZH.md`。
- 全量采集由主控在 e1p1 闭环结束后冻结最终版（写 sha 文件）、运行 `setup_pts2_v1_1.sh final` 之后启动；构建方不启动全量，也不运行 setup final。

## 授权与动机

**授权**：用户 2026-10-08 批准"改采集端"，属于方法改动。

**动机**：train-only 诊断 `runtime/diag_p1_20261008_r1/funnel/avail/`，即 funnel-avail。

- 197 个 bare 失败回合中，约 18% 的目标证据在进入语义环节之前就丢了。
- 只有 37% 的渲染帧进入过 ZPlusM 点云地图，原因有三：
  - 每次决策前的 12 视角 spin 帧，和原地转向产生的帧，都只推进 Stream3R 状态，不提交（`defer_commit_until_translation`）；
  - 合并只取传感器深度 0.05–5.0 m；
  - LRU 131072 @ 0.03 m 驱逐。
- 各项的 oracle 上界：
  - 提交 spin/转向帧 ≈ +2 pp；
  - 深度放到 12 m ≈ +2 pp；
  - 无限记忆 ≈ +2.2 pp，M5t09 已回收约一半；
  - 语义前各项合计 ≈ +6 pp。

**本包的重算**：对旧采集 `bare_redo_train_capture_20261007_r1`（600 回合、164,861 帧）做了只读画像，见 `analysis/old_capture_profile_v2.json`。帧按"产生它的动作"归类：

| 帧来源 | 帧数 | 旧调度下提交入图 | 若提交：现有质量门通过 | 门失败 | 重复位姿（跳过） |
|---|---|---|---|---|---|
| 前进 | 55,227 | 53,931（97.7%） | — | 551 | 699 |
| 原地转向 | 46,835 | 0 | 39,820（85%） | 845 | 6,117 |
| spin 转向 | 54,999 | 0 | 49,645（90%） | 1,060 | 4,204 |
| 初始扫描 | 7,200 | 6,427 | — | 150 | — |

- 旧调度下共提交 60,358 帧，占 36.6%。
- 新调度预计合并约 149,800 次，是旧的 2.48 倍，约 29 次/决策（旧约 11.7 次）。
- spin 帧的度量深度误差：中位数的中位 1.23 cm，前进帧为 1.51 cm。

## 改动（运行时锚点补丁，代码根 `staging/memory_fix_20260921/code` 不变，每个锚点都断言恰好出现一次）

### 1. 提交调度

使用现有 CLI 开关 `--zplusm-navigation-update-schedule every_observation`。旧采集为 `defer_commit_until_translation`，`run_objectnav_v26_eval_h100.sh` 的默认值就是 `every_observation`。

- 两种调度对每个新导航帧都请求 ZPlusM 更新，因此以下各项相同：
  - Stream3R 状态序列；
  - 纯旋转窗口之前的主动 stream reset（`reset_before_rotation_after_rejection`：平移 < 0.05 m 且旋转 ≥ 1° 时）；
  - 度量残差门（median 0.10 / p90 0.20 m）；
  - 128 体素预检。
- 两者唯一的差别：非平移产生的帧是否提交（`commit_point_map`）。
- 已提交的纯旋转窗口走的就是初始 12×30° 扫描已经在用的代码路径。
- 以下帧仍然不入图（v1_1 决定：保持现状，只记录）：
  - 首个导航迭代的帧：它与初始扫描第 0 帧位姿相同，按 `first_navigation_iteration_uses_initial_scan_map` 不请求；
  - 初始扫描第 0 帧：窗口为 2，不能单独重建；
  - 重复位姿帧：worker 规则 `strict_duplicate_static_sensor_pose`。
- MTU3D 自己的输入不变，包括决策帧、占据图和 frontier。

### 2. 合并深度窗口

ZPlusM 地图合并窗口从传感器深度 (0.05, 5.0) m 改为 (0.05, 10.0) m（worker 补丁 P-DEPTH，环境变量 `NAV3R_PTS2_MERGE_MAX_DEPTH_M`；默认 5.0，即原行为，逐次更新记录 `mask_equal_deployed`）。

以下保持 (0.05, 5.0) m 窗口，因此每次接受/拒绝的判定与部署代码一致：
- 尺度/仿射标定；
- 残差门；
- 尺度匹配数；
- `valid_sensor_depth` 预检。

只有被接受窗口中 5–10 m 的像素会被额外合并，并且要通过下面的远带一致性过滤。

**远带传感器一致性过滤（v1_1，开启）**
- 远带指合并窗口内、部署标定窗口外的像素，即传感器深度 d ∈ [5.0, 10.0) m。
- 只有满足 |标定深度 − d| ≤ max(0.10 m, 0.05·d) 的远带像素才合并。标定深度 = 预测深度 × depth_scale + depth_offset，也就是合并时该射线实际得到的深度。
- 近带（< 5 m）与所有门的判定不受影响。
- 依据（v1 冒烟，大场景）：远带只有 62% 的像素在 0.25 m 以内（近带 97%），却占 inflow 点的 16%。
- 每次被接受的更新在 `pts2_merge_band.far_filter` 里记录 {rule, n_far_candidates, n_far_consistent, n_far_kept, n_far_dropped}；band 统计按过滤后的掩码计算，也就是实际合并的点。
- 环境变量 `NAV3R_PTS2_FAR_FILTER`：`abs0.10_rel0.05` 为开，未设或 `off` 为 v1 行为。

其余不变：
- 占据图仍把 > 5 m 截为 5.0（runner）；
- PTv3 预处理 `max_range_m` 12.0（worker 第 5187 行）；
- confidence percentile 5、uniform 超上限。

### 3. 记忆

不变：LRU 131072 @ 0.03 m，写入关闭。M5 策略在下游按 train 重新选择。

### 4. 记录

- **P-TX**：inflow 只含已提交的合并，每个 inflow 文件配一个 `inflowtx_*.npz` 旁车文件，格式与 UND route 包的 U-TX 相同，函数逐字拷贝。
  - 原因：提交旋转帧后，地图几乎总是处在上限；旧 P1 MapState 的回滚启发式在上限处会拒绝工作。
- **P-REQ**：每次合并记录产生它的 `scan_index`。
- **P-AUD**：审计行带 pts2 来源字段。
- 每次被接受的更新都写 `pts2_merge_band`，分近带（< 5 m）和远带（5–10 m），内容包括：
  - 像素数；
  - 标定深度与传感器深度的误差 p50/p90、相对误差；
  - 置信度；
  - 1 m 直方图。

## 不变部分

以下都与 `bare_redo_train_capture_20261007_r1` 相同：
- `selection_train600.json`（sha e05920a8）与场景指纹；
- depthspin 协议；
- BFIX a+b、C0、TEACH、REC；
- bare 驱动的轨迹，逐决策断言等于 bare MTU3D；
- 头缓存格式；
- 调度器（v2 预算，CHUNK 4，ORDER_SEED 20261007，GPU 4/6/7，GPU 5 不跑 habitat）。

## 有效性检查（任一失败都停下来诊断，不剔除回合）

- **A 轨迹恒等**（冒烟 + 全量），用 `compare_old_identity_v1.py` 检查，分两层。
  - **轨迹层：必须精确相等。** 内容包括：
    - 记录：steps、成功判定、最终 DTG、SPL、path_length；
    - 逐动作的 phase、action、位移、DTG、占据图更新；
    - 每个决策的全部离散字段；
    - 目标坐标（≤ 1e-4 m）。
  - **数值层：只报告，不要求逐位相同。** 包括 MTU3D logits、候选框、头缓存的最大差，以及 argmax 一致率。原因是 MTU3D 自身 GPU 数值不确定：旧包同协议两次运行 0/18 个头逐位相同，ground logit 差最大 7e-4。
  - **分叉回合的处理（v1_1 决定）：** 若某回合轨迹层不一致，要定位首个分叉决策，检查它是否为近平局（例如所选候选的 logit 差与数值底噪同量级），并把结论记入 `analysis/identity_divergence_*.json`。该回合的 GT/标签不复用旧包，而是按新记录重新导出。任何回合都不得悄悄剔除。
  - 全量完成后对 600 个回合全部运行。
- **B 合并数**：`pts2_capture_validate_v1.py` 检查：
  - 不存在仅推进状态的更新；
  - spin 帧和原地转向帧都有合并；
  - inflow 的 `scan_index` 多重集与记录中已接受提交的步精确相等；
  - 每个 inflow 都有旁车文件，`check_tx` 通过；
  - 每次决策的合并数随调度按预期上升（预计约 2.5 倍）。
- **C 质量**：按帧来源统计门拒绝率与度量深度误差，spin 帧与前进帧应同量级；远带误差单独报告；`pts2_merge_band` 无 error，且 `mask_superset` 恒为真。
- **D M0 回放**：`m0_replay_check_pts2_v1.py` 逐决策比对 sha / step / count，要求全部一致且无回滚。
- 继承旧检查：
  - navmesh / 深度审计；
  - spin 结构；
  - BFIX / C0 重算；
  - 每个决策一个头缓存和一条教师标签；
  - 审计行的不变量加上 pts2 字段。

## 资源与存储（以冒烟实测为准，见 README）

- 只写记录、inflow（及旁车）、精简头缓存、教师标签；不写视频，交换文件放 /dev/shm。
- inflow 会变大：合并约 2.5 倍，远带点也会增加。具体估计见 README。

## 下游计划（各自另行预注册，参数只在 train 上定）

1. **M0/M5 replay**：用 P-TX inflow 直接严格回放，不需要回滚启发式；M5 仍按 train TA 门重选。v1 冒烟发现：在 LRU 131k 下，新调度的 M0 地图在决策时只剩当前区间的视角（当前区间点占比 100%，旧为 47%）。M5 重选网格将加入更大上限（262k）和保护变体，具体写进以后的 M5 预注册。GT 与标签：轨迹恒等，因此复用 `bare_redo_gt_train_20261007_r1` 的 GT 点云与标签（按 identity 与决策断言一致）。
2. **S1**：prepare，在新 inflow 上；finetune 带门：新 S1 ≥ 旧 S1 且 ≥ R2-init。
3. **rows**。
4. **verifier v3**：用 S1 类别直方图、几何、与 MTU3D 的重叠、时间证据；target 与 readout 对齐；θ 交叉拟合。
5. 在 train 上为 E1+P1 选 θ。
6. M5 重选。
7. 闭环，需要用户批准。

## v1_1 决定（主控，2026-10-08）

1. **远带**：保留 10 m 合并窗口，并开启远带传感器一致性过滤（见"改动 2"）。实现为新的版本化入口 `pts2_capture_worker_entry_v1_1.py`，v1 文件不改。
2. **记忆**：本采集不变；M5 重选加入 262k 上限和保护变体，在以后的 M5 预注册中写定。
3. **恒等判定**：轨迹层必须精确相等；分叉回合按"检查 A"处理，即查近平局、记录、重导 GT，不悄悄剔除。
4. **初始朝向帧**：每回合 1 帧不入图，保持现状，只记录。
5. 本文件是 v1_1 草案；冻结和启动由主控在 e1p1 闭环结束后执行。
