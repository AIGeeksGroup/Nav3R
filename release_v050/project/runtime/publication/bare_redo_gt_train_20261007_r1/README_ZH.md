# 训练侧 GT 回放 v2（bare_redo_gt_train_20261007_r1）

2026-10-07 搭建，范围 build-gt。目前只在冒烟集上跑过，全量尚未启动。

- 方案：`reports/redo_20261007/PLAN_REDO_ZH.md` 第 2 节"GT 回放 v2"。
- 配方：`recipes/recipe_p1.md` 第 2/3 步，`recipe_select.md` A 部分。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `gt_replay_common_v2.py` | 共用回放核心：建 simulator、重新烘焙 navmesh 并核对指纹、读回传感器裁剪面、逐步回放与全部硬检查 |
| `gt_cloud_export_v2.py` | 每个决策导出一份 GT 语义点云。v1 `gt_cloud_export_v1.py` 的后继，**输出格式不变** |
| `train_semantic_labels_v2.py` | 每个决策的候选 GT 标签。v1 `train_semantic_labels_v1.py` 的后继，**标签规则与行格式不变** |
| `make_scene_root_v2.py` | 生成 `scene_root/`：145 个场景的符号链接，外加 annotated scene_dataset_config。已断言与 v1 的 config 内容完全相同 |
| `run_gt_full_v2.sh` | 全量单分片启动脚本。只允许 GPU 4/6/7，启动前要求该卡空闲显存 ≥ 8 GB |
| `run_smoke_v2.sh`、`check_smoke_v2.py`、`negctl_smoke_v2.py` | 冒烟、消费者读取检查、阴性对照 |
| `smoke/` | 冒烟产物（约 26 MB）和 `check_smoke_v2.json`、`negctl_v2.json` |
| `logs/first_smoke_semantic_zero/` | 第一次冒烟的日志，留作语义全 0 bug 的证据 |

## 2. 输入（全部只读）

只读取本次采集 `publication/bare_redo_train_capture_20261007_r1`，不读任何其他包的记录。

- **记录**：`runs/cap_train_chunk*/rollout/records_*.jsonl`，只用 status complete 的记录，`smoke_*` 默认排除。
  - 同一 identity 有多条完整记录时直接报错（对应采集审查的 RISK 2）。
- **元数据**：`selection_train600.json`、`expected_fp_train600.json`。
- **产生该记录的 run 目录内的文件**：
  - `navfix_navmesh_audit.jsonl`、`depthspin_depth_audit.jsonl`；
  - `teacher_labels.jsonl`，只有标签脚本读；
  - `clouds/head_<id>_<k>.npz`，只有标签脚本读，提供候选框和 real mask；
  - `clouds/inflow_<id>_<k>.npz`，只读 `update_poses`、`reference_pose_c2w_opengl`、`decision_index`，用于相机位姿检查。
- **场景与语义**：
  - `scene_root/` 中的链接指向 `objectnav_hm3d_v2/data/scene_datasets/hm3d/train/<dir>/<scene>.basis.{glb,navmesh}`
    和 `datasets/physbench_hm3d_train_semantics_v02_20260920T075601Z/extracted/<dir>/<scene>.semantic.{glb,txt}`；
  - 回合内容来自 `objectnav_hm3d_v2/.../train/content/<scene>.json.gz`。

## 3. 输出（格式与 v1 相同，消费者只需改路径）

**`gt_clouds/train/`**

- `<identity>_<k:04d>.npz`，字段与 v1 一致：
  - `xyz_rel_fp16`：fp16 世界坐标减去 origin；
  - `origin`：fp32，回合起点；
  - `instance`：int32；
  - `targets`：int32；
  - `step`。
- 点云内容：f_0..f_s 所有帧按 stride 4 反投影，再做 0.03 m 体素去重，每个体素保留最早一次观测到的点。
- 另有 `index_<tag>.jsonl`、`categories_<scene>.json`、`done_<tag>.json`。
- 新增 `replay_audit_<tag>.jsonl`：每个回合的指纹、裁剪面以及各项检查的计数和最大误差。

**`out/shard_<tag>/labels_<tag>.jsonl`**

- 每个决策一行，v1 的全部键都保留。
- 新增 3 个键，所有消费者都会忽略：
  - `label_schema`；
  - `n_gt_points_voxdedup`；
  - `positives_voxdedup`：同一规则在体素去重点云上的结果，作敏感性分析用。

**各消费者需要改的地方**

| 消费者 | 修改 |
|---|---|
| `r1_proposal_analysis_v1`、`r1_calibrate_proposals_v1`、`r2_*` | `--labels <pkg>/out --gt-index <pkg>/gt_clouds/train` |
| `mh_replay_v3` | `--gt-root <pkg>/gt_clouds/train`，`--inflow-glob` 指向新采集的 `runs/cap_train_chunk*/clouds` |
| `mh_eval_v1` | 常量 `L` 改为本包 |
| `s1_prepare_clouds_v1` | GT 部分只需改 `--gt-root`。但它读的是旧采集的 `clouds/<id>_<k>.npz`（字段 `points_world` 等），新采集只有 inflow 格式，需要另写 M0 replay 版的 prepare（recipe-p1 第 4 步）。这一点与 GT 无关 |

## 4. 相对 v1 的修改

**1. 深度裁剪面（v1 的 bug）**

- v1 用记录里的 `depth_range_m` 作为深度传感器的 near/far，当时这个字段是被硬编码的 0.5/5.0，即渲染裁剪面。语义传感器却用默认值。结果是"看穿"得到的深度点被打上了近处物体的 id。
- v2 不设置 near/far，也从不读取 `depth_range_m`。
- rgb、depth、semantic 三个传感器读回的值都是 0.01/1000，并且与该场景的采集 depth 审计行相同。

**2. navmesh（v1 的 bug）**

- v1 用的是自带 navmesh（r0.10 / h1.5 / cell0.2）。
- v2 先加载自带 navmesh，再用 `set_defaults()` + r0.17 / h1.41 / climb0.10 / cell_height0.05 重新烘焙，代码与 runner 的 `_navfix_rebake` 相同。
- 指纹（sha16、n_vert、area）必须同时等于 `expected_fp_train600.json` 和采集 run 目录中该场景的全部审计行。

**3. 回放每一个动作**

- initial_scan 用 `scan_turn_left` 30°；decision_spin 和导航中的转向、前进照常执行；STOP 不调用 simulator。
- 与 runner 一致，每个回合新建一个 simulator。

**4. 逐步硬检查**

任何一项超差，就抛出 `ReplayMismatch` 并中止该分片，不会悄悄剔除。

- 每个记录了 `evaluation_only_dtg_m` 的步（含决策步），回放的测地 DTG 与记录之差 ≤ 1e-4 m。v1 只是回合级的软标记，阈值 0.05 m。
- 每个动作的位移与 `displacement_m` 之差 ≤ 1e-5 m。
- 碰撞标志相同。
- 起点吸附距离、初始 DTG、最终 DTG 都相同。
- STOP 必须是最后一个动作。

**5. 相机位姿检查**

记录里没有逐步的 agent 位置，采集中唯一的位姿记录在 inflow 里。

- 每个 ZPlusM 合并帧的传感器 c2w 位姿，必须按时间顺序等于某个回放帧的位姿（≤ 1e-4）。
- 每个决策的 reference pose（decide 请求的 poses[-1]，即 f_{s−1}），必须等于本决策或更早某个决策的决策前帧位姿。

**6. 语义健全性（搭建中新发现的问题）**

- habitat-sim 只在存在 COLOR 传感器时才设置 `requires_textures`（`simulator.py:105`）。
- 去掉 rgb 传感器后，HM3D 的语义纹理不会加载，所有 instance id 都是 0。第一次冒烟就出现了这种情况，见 `logs/first_smoke_semantic_zero/`。
- v2 保留 rgb 传感器，和 v1、runner 一致。
- 新增两项检查：语义场景对象数 > 0；每个回合非 0 语义像素比例 ≥ 0.05。

**7. 距离窗**

- 改为 z ∈ (0.03, 12.0) m，由 `--z-min/--z-max` 控制。
- 这是 **lead 待定事项**，见第 6 节。

**8. 候选框（标签脚本）**

- v1 读 `candidate_boxes.json`，它等于记录中候选框四舍五入到 4 位，并且只覆盖有 .pt 缓存的决策，约占 55%。
- v2 读 `head_<id>_<k>.npz` 的 `query_locs_mtu3d`（fp32 全精度）和 `real_obj_mask`，并断言它们与记录的 `decision_trace[k].details` 完全相同。
- 每个有 head 缓存的决策都写一行。

**9. teacher**

- 改读 run 目录的 `teacher_labels.jsonl`（schema `nav3r-redo-teacher/v1`，字段嵌在 `teacher` 下，可以为 null），并核对 step 和候选数。
- teacher 为 null 时，`teacher_kind = null`，`teacher_positives = []`。

**10. 写盘方式**

- 一个回合全部检查通过后才写出。
- 点云先写到 `.tmp_<id>/`，再整体移入目标目录，因此失败的回合不会留下可被消费者读到的文件。

**11. 去重时机**

- v1 在点数超过 60 万时每帧都去重；v2 在点数超过 max(60 万, 上次去重后点数的 2 倍) 时才去重。
- 导出结果完全相同，因为去重总是保留每个体素最早的点，导出时也总会再去重一次。差别只在 CPU 开销。

**12. 盒内计数**

- 按 x 排序后取 slab，在 slab 上使用与 v1 完全相同的不等式，结果相同，只是更快。

## 5. 冒烟结果（runs/smoke_cap_g4，2 个回合，18 个决策，GPU 6，单进程）

**回放与检查**

- 两个场景的 navmesh 指纹都等于预期值和采集审计（19fee7404ea34664 / 705f52bc8de84e6c）。
- rgb、depth、semantic 三个传感器的裁剪面读回都是 0.01/1000。
- 每个脚本各检查：
  - DTG 639 步，最大误差 0.0；
  - 位移 662 步，最大误差 0.0；
  - 碰撞 638 步；
  - 合并位姿 267 个，最大误差 0.0；
  - reference pose 18/18 等于当前决策的 f_{s−1}，误差 0.0；
  - 最终 DTG 误差 0.0。
- 非 0 语义像素比例：0.943 / 0.997。

**阴性对照（`negctl_v2.json`）**

- 不加扰动：通过。
- 少执行 1 次转向：在第 24 步被位移检查拦下。
- 不重新烘焙 navmesh 并绕过指纹检查：被起点吸附检查拦下。
- 裁剪面设为 0.5/5：被裁剪面读回检查拦下。

**格式**

- npz 的键和 dtype 与 v1 文件完全相同。
- 每个决策 1 个文件，step 与记录一致，点数单调不减。
- 标签行包含 v1 的全部键，候选与 head 缓存对齐。
- 读取路径：`r2_train_pointsem_v2.load_index` 直接导入调用；r1 和 mh_eval 的 glob 照原样执行。

**标签**

- 18 行。2 个回合的目标都是床：
  - 成功回合从决策 3 开始 observed，3 行有正例，GT 正例是 bed 实例 196 的候选，target mass 0.53–1.0；
  - 失败回合 0 个目标点，没有正例。
- 正例共 9 个（raw 计数）对 8 个（`positives_voxdedup`），其中 7 个两者相同；有正例的 3 行中有 2 行两种口径不同。

**GT 对 ZPlusM 重建点的覆盖率（NN ≤ 0.10 m）**

| 距离窗 | 全部点 | conf ≥ p25 | conf ≥ p50 |
|---|---|---|---|
| v2 窗 | 0.897 | 0.96 | 0.98–0.99 |
| v1 窗 (0.52, 4.98) | 0.894 | — | — |

- 未覆盖的点主要是远处的重建误差：重建深度 > 5 m 的点覆盖率只有 0.34–0.56。不是 GT 缺点。

**耗时**

- 导出 6.7 s / 16.1 s 每回合（163 / 500 步）。
- 标签 13.3 s / 59.0 s 每回合。
- 每个进程约占 1–1.5 GB 显存，按整卡用量差值估计，UNVERIFIED。
- 主要是 CPU 开销。

## 6. 待 lead 决定

1. **距离窗**
   - 默认 (0.03, 12.0) m：下限是 near 0.01 + 0.02，与 v1 的余量写法相同；上限等于 PTv3 的 `max_range_m` 12，也与 PLAN R3 一致。
   - 依据：
     - ZPlusM 合并点的相机 z 只有 0.009% 超过 12 m，2.6% 超过 5 m，最小 0.26 m；
     - v1 窗 (0.52, 4.98) 漏掉了 0.26–0.52 m 的近处点和 5 m 以外的点。
   - 影响：
     - 对覆盖率影响很小（+0.3 pp）；
     - 主要影响远处 MTU3D 候选的 support 计数，进而影响正例数。
2. **support 计数口径**
   - v1 用未去重的累计点数，阈值 ≥ 50。新协议每次决策前转 12 圈，同一表面会被重复计数，support 变大，更容易过 50。
   - v2 主字段保持 v1 口径，另外给出 `positives_voxdedup`（0.03 m 体素去重后再计数）供比较。
   - 需要决定以哪个为准，或者两个都报告。
3. **标签覆盖范围**
   - v2 对所有决策都写标签，v1 只写有 .pt 缓存的决策。
   - 下游选参（如 mh_eval 的 OSG）分母会变，按 PLAN 这是预期之内。
4. **fp16 相对坐标（格式未改）**
   - 离起点 16–32 m 时量化误差为 1.6 cm，32–64 m 时为 3.1 cm。相对 0.10 m 的 NN 标注可以接受。
5. **重复完整记录**
   - 采集重试可能产生同一回合的两条完整记录，目前处理方式是报错停下。如果出现，由 lead 决定保留哪一条。

## 7. 全量运行（采集全部完成之后）

示例：每张卡 2 个分片，共 6 个分片。先跑 export，再跑 labels，两者也可以同时跑，但总进程数要符合显存规则。

```
bash run_gt_full_v2.sh export 4 0 6   # ... 分片 0..5 分别放在 GPU 4/6/7
bash run_gt_full_v2.sh labels 4 0 6
```

**成本估计**

- 平均步数约 270–280，平均约 8.5–10 个决策，按现有 62 个完整记录估计，有偏。
- 单进程：导出约 9–10 s/回合，600 个回合约 1.6 h；标签约 25–35 s/回合，约 4–6 h。
- 合计约 6–8 进程·小时，GPU 几乎空闲，主要是 CPU。6 个分片的墙钟约 1–1.5 h。

**存储估计**

- GT 点云约 5–10 GB（冒烟平均 1.45 MB/决策，13 MB/回合）。
- 标签 jsonl 约 25 MB。
- 审计文件约 1 MB。

**保留与删除**

- GT 点云可以重新生成（约 1.5 h），在最后一个消费者（S1 prepare、mh_replay、R1 proposal 分析）用完之后，列清单交给用户批准删除。
- 标签 jsonl、replay_audit、done 文件永久保留。
