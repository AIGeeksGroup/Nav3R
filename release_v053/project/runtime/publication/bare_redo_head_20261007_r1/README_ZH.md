# 身份头（q 头）训练流水线 v2（重做，2026-10-07）

包：`publication/bare_redo_head_20261007_r1/`。依据：`reports/redo_20261007/PLAN_REDO_ZH.md` 第 2 节（身份头、θ_D）、`recipes/recipe_head.md`、采集包 `bare_redo_train_capture_20261007_r1/ADDENDUM_REVIEW_FIXES_ZH.md`（RISK 2 / RISK 4）。

**状态**：代码已构建，已在 2 回合冒烟采集上端到端跑通（结果无意义，只验证代码路径）。完整采集尚未结束，**未做正式打包和训练**。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `g0prime_v2.py` | G0′ 用的冻结 MTU3D stage-2 ground head / Decision head（取自采集的代码根和 checkpoint） |
| `pack_q_rows_v2.py` | 第 1 步：从新采集打包出唯一的 q 行文件，逐行做校验（含 G0′） |
| `relabel_strict_v2.py` | 第 2 步：严格标签。规则与 v1 相同，已删除 val E7 部分 |
| `export_trainer_inputs_v2.py` | 第 3a 步：q 行文件 → 训练器的 `--packed` 和 `--feature-cache` |
| `f3_head_fusion_train_v1c.py` | **未改动**的训练器，字节级拷贝，sha256 `41be8421…` |
| `train_q_heads_v2.sh` | 第 3b 步：训练包装脚本，参数与部署时一致，seed 为 42 / 123 / 777 |
| `median_seed_v2.py` | 第 3c 步：按 selection 中位数规则选 seed |
| `dec_override_calibration_v2.py` | 第 4 步：θ_D 校准，严格执行预注册规则 |
| `f3_head_infer.py` | 部署用的 Head 类，字节级拷贝（与 depthspin / navfix 包相同），sha256 `352eff5a…` |
| `smoke_test_v2.sh` | 冒烟端到端测试，输出到 `smoke/` |

## 2. 生产运行顺序（采集完成并通过 `redo_capture_validate_v1` 之后）

```bash
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=     # 除训练外都在 CPU 上跑
$PY pack_q_rows_v2.py --out qrows/qrows_v2.pt               # 600 个回合不全时会拒绝写出（--allow-missing 可放行）
$PY relabel_strict_v2.py qrows/qrows_v2.pt strict_labels
$PY export_trainer_inputs_v2.py qrows/qrows_v2.pt trainer_inputs
GPU=5 bash train_q_heads_v2.sh                              # GPU 4/6/7 会被拒绝；GPU=cpu 也可以
$PY median_seed_v2.py runs_strict strict_median_runs_v2
mkdir -p dec_override && $PY dec_override_calibration_v2.py dec_override/dec_override_calibration_v2.json
```

所有脚本都拒绝覆盖已有输出。只写本包目录，不写字节码。采集目录和代码根都只读。

## 3. 输入

- 采集包 `bare_redo_train_capture_20261007_r1`：
  - `runs/cap_train_chunk*/{clouds/head_*.npz, teacher_labels.jsonl, rollout/records_*.jsonl, launch.json}`
  - `selection_train600.json`，sha `e05920a8…`，与旧的 `selection_used.json` 相同
  - `package_config.json`
- S2 切分：`ptv3/bare_v182b_scene_split_S2_20260919.json`，sha `85cab516…`，**原样复用**，101 / 20 / 24 个场景。
- G0′ 用的模型：
  - 代码根 `staging/memory_fix_20260921/code/third_party/MTU3D`，也就是采集的 code_root；
  - 配置 `configs/embodied-pq3d-final/embodied_vle.yaml`；
  - checkpoint `mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin`，sha `cf3dd776…`。脚本会断言它等于每条记录里的 `mtu3d_stage2_checkpoint_sha256`。
- 目标位置：train content 中的 `goals_by_category[].position`，取法与 v1 相同。

## 4. 输出（生产）

- `qrows/qrows_v2.pt` 和 `.report.json`：q 行文件。
  - 内容：meta（含 identity、场景、类别、决策序号、S2 分区、step、run 目录、教师字段、逐行 G0′）、offsets、qfeat（fp16）、query_locs、real、ground / decision logits。
  - 报告包含：各类计数、G0′ 统计、负对照、交叉校验、去重和忽略的部分输出、输入 sha。
- `strict_labels/strict_positives.json`：格式与 v1 相同，`'identity:decision' → [idx]`，每行都有键。另有 `relabel_stats.json`。
- `trainer_inputs/packed/pack_00.pt`、`trainer_inputs/frozen_features.pt`、`export_report.json`。
- `runs_strict/s_q_mlp_s{42,123,777}/`：`best_head.pt`、`result.json`、`train.log`、`launch_v2.json`。
- `strict_median_runs_v2.json`（v1 格式）和 `strict_median_runs_v2_detail.json`（含 checkpoint 的 sha）。
- `dec_override/dec_override_calibration_v2.json`：v1 的表格，加上整数计数和 `rule_choice`（θ 为完整浮点数）。

## 5. 与 v1 的差异及原因

| 环节 | v1 | v2 | 原因 |
|---|---|---|---|
| 采集缓存 | 每个决策 21.9 MB（batch + local_memory） | 精简的 head npz，约 0.2 MB | 计划规定的存储规则 |
| 打包键 | 按 `teacher_labels_complete600.jsonl` 的行打包 | 只认 `cap_train_chunk*` 目录中有完整记录的 identity；按 identity 去重，跨目录重复时取 launch 最早的那份；每个决策必须恰有一个 head 文件和一条教师行；排除 `smoke_*` | 审阅 RISK 2：崩溃或 OOM 重试会留下部分输出 |
| 逐行校验 | G0：在缓存的 batch 上重跑冻结前向，差值为 0 | **G0′**：冻结 ground head 作用于 qfeat，在真实候选上与 baseline logits 的差 ≤ 1e-2；再加负对照，以及与记录 / 教师行的交叉校验（见第 7 节） | 精简缓存没有 batch，无法重跑前向（审阅 RISK 4） |
| 场景不在 S2 中 | 静默记为 `'none'` | 直接失败 | 正确性 |
| 严格标签 | 读取 val E7 状态，计算 PR 曲线 | **删除 E7 部分**，规则函数逐字照抄 | 审计 M1 |
| 训练输入 | 冻结前向产生的 logit / qfeat，6 个交错的 shard | 直接使用采集的 qfeat（fp16）和 baseline logits，单个 `pack_00.pt` | 不需要前向；v1 的 G0=0 说明二者等价 |
| geom / ptv3 | F1 的 22 个几何量和 PTv3 池化特征 | 全 NaN 的 (N,22) 和 fp16 的 (N,0) 占位 | 需要 local memory，精简缓存没有。对 qfeat+logit 无影响，见第 6 节 |
| 结构族 | 18 个 run 的网格，事后选定 q 和 gpq | 事先固定为 s_q_mlp | 审计 M1 |
| θ_D | 选出的值精度 0.8997，被取整为 90% | 用整数精确比较，不取整；脚本内直接给出选择 | 审计 B10 |

## 6. 决定及理由

1. **行纳入：每个已用回合的每个决策都入行，教师为 null 的也算。**
   - v1 只有 6,599 / 6,653 个决策入行。这是"按教师文件打包"的副作用，不是设计上的选择。
   - 严格标签、训练器、θ_D 都不使用教师。
   - 部署时，头和规则 D 在每个决策上都会作用。
   - 用 `--require-teacher` 可以复现 v1 式的排除。目前教师为 null 的约占 0.5%。**待用户确认。**
2. **geom 用 NaN 占位。**
   - 训练器会用它计算 `geom_mu` / `geom_sd` 缓冲，所以 `best_head.pt` 里这两个缓冲是 NaN。qfeat+logit 头从不使用它们。
   - 已验证部署端的 `F3Head` 能加载，融合 logit 与训练端完全一致。
   - 如果误用 geom 或 ptv3 作为输入，训练会直接报错或出现 NaN loss。
   - 训练日志里的 `nanvar` 警告是预期内的。
   - 如果希望缓冲全是有限值，可以改成 0 占位（一行改动，**待定**）。
3. **G0′ 容差为 1e-2。**
   - 实测最大 4.3e-3（383 行），Decision head 最大 6.6e-4。差异来自 qfeat 的 fp16 存储。
   - 负对照（把 qfeat 错位一行）的差约 11–12，说明这个检查有区分力。
4. **中位种子**：`sorted([(selection 选中率, run 名)])[len//2]`，与 `f3_summarize_v1.median_seed` 相同。并列时按名字排序。
5. **θ_D 选择规则**：
   - 网格为 selection 决策最大融合 logit 的百分位 (50, 60, 70, 75, 80, 85, 90, 95)；
   - 用整数判定：`10·中 ≥ 9·触发`，并且 `100·误触发 ≤ 3·无目标行`；
   - 在满足条件的阈值中，取严格行覆盖最大者；覆盖并列时取网格中靠前的那个（θ 最低），与审计 `rule_d_recalib_v1.py` 中 `max()` 的行为一致；
   - 预注册没有写并列规则，因此这里明示。
6. **仍不做的事**：
   - F4（推理时 `.half().float()`）属于部署侧，需要另行批准；
   - B3（只在决策序号 ≥ 4 上校准）只在报告中说明；
   - 不加类别规则。

## 7. 校验清单（`pack_q_rows_v2.py`，任一条失败都整体失败）

- npz 中的 identity、决策序号、类别与文件名、记录、教师行一致。
- 候选数和真实候选数与教师行的 `candidate_count` / `real_object_count` 一致；real mask 与记录一致。
- 以下各项与记录相比，最大绝对差 ≤ 1e-5（实测为 0）：
  - query_locs；
  - ground / decision logits；
  - 中心点坐标 (a,b,c)→(a,c,b) 之后的位置，与 runner 自己换算的 `candidate_locs_habitat_world_xyz` 相比。严格标签依赖这个坐标约定。
- 教师行的 step 等于记录中的 step。
- logits 和 qfeat 全部有限，说明没有 padding。
- G0′ 满足容差，负对照有区分力。
- 每条记录的 stage-2 sha 等于 G0′ 使用的 checkpoint。
- 所有场景都在 S2 中。

## 8. 冒烟结果（`smoke/`，2 个回合，18 行，分区强制设为 decision_index % 3）

- pack：G0′ 最大 3.70e-3，负对照 10.77，交叉校验全部为 0，教师为 null 的 2 行。
- relabel：3 个严格行，6 个严格正例。
- export 和**未改动的训练器**：
  - 3 个 seed，各 2 个 epoch，在 CPU 上跑通，日志中 `missing keys 0`；
  - 在 GPU 5 上另跑了 1 个 seed，结果与 CPU 完全相同。
- median：s42，三者并列，按名字排序选中。
- θ_D：代码路径跑通（数值无意义）。
- 用部署端的 `F3Head.apply` 加载冒烟 checkpoint，与训练端融合 logit 的差为 0。

## 9. 预期行数

截至 09:15 UTC，已有 41–45 个回合完成。

- 同样这些回合，v2 有 350 个决策，v1 有 452 个，比值 0.77，回合级 bootstrap 95% CI 为 [0.65, 0.94]。
- 按这个比值外推全量：约 **5,100 行**，CI 约 4,300–6,200。
- 先完成的是短回合，所以这个估计不确定（**UNVERIFIED**）。
- **原来"≥ 5000 行"的门槛可能通不过**。只报告，不改门槛。

其他比例：
- 决策序号 ≥ 4 的行约占 53%，外推约 2,700 行（原门槛 ≥ 2500）；
- 教师判为物体的行约占 69%（原门槛 30–75%）。

## 10. 存储与成本

**存储**

| 内容 | 大小 | 处理 |
|---|---|---|
| q 行文件 | 平均约 104 个候选/行，每个候选约 1.58 KB，约 0.8–1.2 GB | **保留** |
| `trainer_inputs/` | 约 1.0–1.3 GB（qfeat 的副本，加 NaN 占位） | 可由 q 行文件在 1 分钟内重建；训练和 θ_D 完成后是否删除，由用户决定 |
| `runs_strict/` | 约 3 MB | 全部保留 |
| 冒烟 | 约 10 MB | — |
| 采集中的精简 head 缓存 | — | 是否删除由用户决定 |

**成本**
- 打包、严格标签、导出：在 CPU 上各约 1 分钟。打包约 0.1 s/回合，估计值。
- 训练：v1 每个 seed 约 14 分钟（GPU）。3 个 seed 并行时，每个进程约 1.5–2 GB 显存，属于估计（**UNVERIFIED**）。
- θ_D：不到 1 分钟。
