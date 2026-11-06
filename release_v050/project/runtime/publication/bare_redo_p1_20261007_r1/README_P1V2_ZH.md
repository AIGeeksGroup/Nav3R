# P1/S1 点云分支训练流水线 v2（build-p1，2026-10-07）

**状态**：已搭好并做过小规模测试，**未做全量运行**。全量运行需要三个前提：采集完成；GT v2 和标签 v2（build-gt，`bare_redo_gt_train_20261007_r1`）完成；负责人确认 `PREREG_P1V2_DRAFT_ZH.md`。

**依据**：
- `reports/redo_20261007/PLAN_REDO_ZH.md` 第 2 节
- `recipes/recipe_p1.md`
- 审计条目 m2、m4、m5、M2/F5、F1

**范围**：只用 train600，S2 切分不变（101 / 20 / 24 个场景）。只用 GPU 5，并且只跑纯 PTv3/torch，不跑 habitat。

## 输入

| 输入 | 路径 |
|---|---|
| inflow + 头缓存 + 记录 | `publication/bare_redo_train_capture_20261007_r1/runs/cap_train_chunk*/`（只取完整记录所在的 chunk；不读 smoke；同一 identity 有两条完整记录时直接报错，规则与 build-gt 一致） |
| GT v2 | `publication/bare_redo_gt_train_20261007_r1/gt_clouds/train/<id>_<k:04d>.npz`（v1 格式；k = decision_trace 下标，`step` 已校验） |
| 标签 v2 | `.../out/shard_*/labels_*.jsonl`（v1 格式；`positives` 字段） |
| 部署代码根 | `staging/memory_fix_20260921/code`（worker sha a7c52c11…） |
| 部署的 p1_proposals.py | `bare_depthspin_rerun_20261006_r1`（sha 0a40ed5f…，与该包 pin 一致） |
| S1 头初始化 | R2 v2 头 `bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt`（sha 0504e96c…） |
| 旧 S1（只用于对照门） | `bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2`（backbone 4d7f1ab9…，head 828a8590…） |

R2 v2 头是在旧协议点云上训练的，只用作初始化。新数据上 step 0 的 selection 指标就是它的成绩。

## 脚本

| 脚本 | 作用 |
|---|---|
| `p1v2_common.py` | 公共模块。MapState 的 M0（LRU 131072）和 M5t09 逐字复制自 `mh_replay_v3.py`，**新增事务回滚**；另含部署常量、inflow 索引和 GT I/O |
| `m0_replay_check_v2.py` | M0 replay，逐决策核对 sha。同时用 v1 逻辑（不处理回滚）锁步重放，作对照 |
| `s1_prepare_clouds_v2.py` | S1 训练数据：M0 replay → 部署预处理 → GT v2 标签 → 紧凑 npz |
| `s1_finetune_pointsem_v1.py` | **原脚本的逐字节副本**（sha 355a434a…），每次启动都核对 sha |
| `s1_eval_ckpt_v2.py` | confirmation 门：goal mIoU，分训练精度（bf16）和部署精度（fp32 编码 + fp16 缓存，按坐标精确匹配做 Morton 重排）两种 |
| `p1_stream_rows_v2.py` | 用新 S1 做 M5t09 replay，流式完成编码 → 头 → 聚簇 → 取前 16 → 手工特征和簇均值特征 → 纯度标签 → 保护集更新 |
| `p1_train_verifier_v2.py` | verifier：mlp_hand_ptv3，前 16 个簇，purity30，3 个 seed，按 selection AUROC 选，fp32 |
| `p1_calibrate_v2.py` | P_raw Platt：训练分区、有点云的决策、标签 v2 的 positives |
| `p1_theta_q_v2.py` | θ_q：预注册规则加部署语义反事实 |
| `r1_train_verifier_v1.py`、`r1_calibrate_proposals_v1.py` | 原脚本的逐字节副本，作库调用，带 sha 校验 |
| `run_p1v2_chain.sh` | 生产链。用 `STAGE=check|prepare|finetune|gate|rows|verifier|cleanup` 选阶段；跑完 gate 后必须停下 |
| `tests/` | 测试脚本和小结果。合成标签的产物不得用于训练 |

## 相对 v1 的改动

1. **点云来源（m2）**
   - v1：confidence 驱逐的采集点云。
   - v2：对 inflow 做 M0 replay，即部署用的 LRU 131072，体素 0.03。逐决策核对采集记录里的 map sha。
2. **事务回滚（新发现）**
   - worker 在 `_merge` 之后若因"Only N trusted voxels"失败，会把地图回滚；但 inflow 已经记下了这次 merge。
   - v2 用两个信号识别回滚：重复的 `update_steps`，或决策时 `map_step` 等于当前步减 1。识别后恢复快照。
   - 如果地图已到上限时发生回滚，直接报错，因为那种情况下拒绝与策略有关。
3. **预处理（m2）**
   - percentile 从 25 改为 **5**；超上限处理从 confidence 改为 **uniform**。
   - 其余参数：grid 0.02，max_points 131072（M5t09 下等于 cap），min_points 128，min_conf 1e-5，12 m，法向邻居 16。
   - 参考位姿取 worker 编码时实际用的位姿。
   - 断言预处理后的体素数等于采集时在线 PTv3 的点数（`highres_point_count`）。
4. **标签**
   - 来自 GT v2：near/far 用默认值，navmesh 重新烘焙，包含 decision_spin。
   - 最近 GT 点距离 ≤ 0.10 m，规则与 v1 相同；`step` 与记录逐决策对齐。
5. **存储**
   - 只保留微调脚本会读的字段，用 `savez_compressed` 保存。
   - grid 存 int16，batch 存 int8，原始 confidence 存 fp16（模型不读这一项）；模型读到的数组全部保持 fp32。
   - 已测试：模型输入张量逐位相等。
6. **S1 微调**
   - 脚本和参数都不改：`--epochs 2 --eval-every 400`，lr 2e-5 / 3e-4，accum 4，bf16，seed 42，sel-limit 160。
   - `--prepared-val36` 指向**空目录**，不读任何 val 数据（m5）。因此 result.json 里 val36 一项全为 0，这是预期结果。
7. **启动门（m5）**：val-36 门换成 train confirmation 门，见预注册草案。
8. **verifier（m2）**
   - 训练数据改为 M5t09 replay、新 S1、部署预处理，只用**前 16 个簇**（v1 用全部簇）。
   - 簇均值特征按部署方式计算：GPU 上对 fp16 缓存取 `.float().mean(0)`，得到 fp32（v1 存的是 fp16 均值）。
9. **Platt**：训练分区；positives 来自标签 v2。
10. **θ_q（M2/F5、F1）**
    - 严格按预注册规则选，不再用 step A 覆盖。
    - 反事实按部署语义：前 16 个簇、q > P_raw、只计决策 index ≥ 4，规则 D veto 可选。
    - v1 语义的结果只作对照。
11. **provenance（m4）**：每个产物都写入输入路径和 sha。新 S1 的 sha 必须写进下游 arm 配置和记录。

## 测试结果（`tests/`）

| 测试 | 结果 |
|---|---|
| M0 replay：smoke | 18/18 sha 一致；v1 逻辑只有 6/18 |
| M0 replay：生产 56 回合 / 470 决策 | **470/470 一致**；v1 逻辑 416/470。4 个回合有首个 merge 被回滚（113–198 点） |
| prepare v2（合成标签） | 6 + 3 个回合，30 个决策，0 错误，预处理体素数全部等于在线计数。满容量点云约 5.5 MB 一个 |
| 紧凑格式无损 | 模型输入张量逐位相等。部署路径在编码器本身确定的决策上逐位相等；PTv3 自身的非确定性最大约 0.09 |
| 微调 dry run（原脚本，3 步） | 跑通，显存峰值 8.4 GiB（约 11 万点） |
| 流式路径（3 + 5 回合） | 跑通；聚簇结果与部署的 `PointProposer.propose` 一致（4/4）；Morton 重排精确；每决策约 1.9 s；显存 1.7 GiB |
| verifier / Platt / θ_q（合成数据） | 代码路径跑通；index < 4 的插入被正确跳过 |

其他发现：

- **训练精度与部署精度不一致**：训练路径是 bf16，而且没有 RNG fork；部署路径是 fp32 编码加 fp16 缓存。两者特征余弦相似度 0.95–0.996，argmax 一致率 98–99.5%，但 goal 类 p > 0.5 的点数可相差 2 倍。原因是 S1 脚本按要求未改。为此 gate 同时报告部署精度。
- **训练路径本身不确定**：同一输入跑两次，特征最大绝对差约 2–3。

## 估算

- **GPU 5**：S1 微调约 0.7 h（峰值约 10 GiB）；gate 约 0.3 h；流式 rows 约 1 h 墙钟（4 个进程，每个 1.7 GiB）；verifier 等几分钟。合计约 2–3 GPU-h。
- **CPU**：M0 检查约 15 min；prepare 约 15 min（24 进程）。

| 存储内容 | 大小 | 处理 |
|---|---|---|
| prepared 点云 | 约 5,000 个 × 约 5.2 MB ≈ 25–35 GB | 临时，gate 跑完删除 |
| S1 checkpoint | 435 MB | 保留 |
| rows + 簇特征 | 约 50–100 MB | 保留 |
| verifier、json | < 5 MB | 保留 |
