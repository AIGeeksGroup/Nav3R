# Nav3R 发布清单（GitHub + Hugging Face）——对应论文 v049（2026-10-28）

> 2026-11-05 更新：论文最新版是 v050，只改表述，实验结果与 v049 相同，本清单的文件范围不变。

- 服务器路径都相对 `workspace/physbench_nav3r_objectnav_20260814/runtime/`，`publication/` 简写为 `P/`。
- 本清单只列"应该发布什么、在哪里"，还没有上传任何东西。

## 0. 发布前提
1. **时间与匿名。** ICRA 2027 是双盲评审（作者 2026-11-05 确认）。
   - 评审结束前，公开仓库和 HF 页面不要出现作者或机构信息。
   - 评审期如需给审稿人代码，用匿名镜像（例如 anonymous.4open.science）。
   - AIGeeksGroup/Nav3R 的 HF 页面已经公开，论文正文不要引用它。
2. **许可证会传递到我们的权重上**：
   - Sonata 预训练权重是 CC-BY-NC 4.0，我们微调的 PTv3 主干因此也只能非商用；
   - STream3R 是 S-Lab License 1.0（非商用），ZPlusM 重建权重受此约束；
   - FastSAM 是 AGPL-3.0；
   - MTU3D 的许可需要再核对。
3. **HM3D 数据不能再分发**（Matterport 使用协议）。
   - 场景、渲染帧以及由场景生成的点云，原则上都不上传。
   - 只发布回合 ID、位姿、指标和生成脚本。需要的话先核对协议再决定。
4. **现有私有仓库 ZplusM/Nav3R 定位为完整研究档案，继续保持私有。** 它的内容停在 10-04，10-07 之后的重做训练、闭环、消融、理解实验都还没归档，需要补一次。
   - 对外发布另建一个干净的仓库，只放论文最终版需要的东西。

## 1. Hugging Face · 模型仓库（权重）

### 1.1 论文最终版 Nav3R 的点分支（新，**尚未上传过**）
来源：`components_e1p1.json`（`P/bare_redo_closedloop_e1p1_20261008_r1/`，状态 PRODUCTION）。

| 文件 | 服务器路径 | 大小 | sha256（前 16 位） |
|---|---|---|---|
| PTv3 主干（由 Sonata 微调，S1） | `P/bare_redo_p1_20261007_r1/runs/s1_ft_v2/best_backbone.pt` | 434.0 MB | `b3a40f6c3e21ac20` |
| 逐点目标语义头 | `P/bare_redo_p1_20261007_r1/runs/s1_ft_v2/best_pointsem.pt` | 1.4 MB | `7fd17f6e9432c7f5` |
| 簇校验器（purity30） | `P/bare_redo_p1_20261007_r1/runs/verifier_v2_1_purity30/verifier_mlp_hand_ptv3.pt` | 0.6 MB | `0fd7856a5f60cba8` |
| Platt 校准（a 0.3574，b −1.1643） | `…/verifier_v2_1_purity30/calibration.json` | 2 KB | `bc3bfb39dd1a9087` |
| 门控阈值（θ_q 0.6，persist 2） | `…/verifier_v2_1_purity30/theta_q_e1p1.json` | 30 KB | `e0cfa97785bf12e1` |
| v182b 适配器（只用来实例化点云管线，写入关闭，不影响输出） | `ptv3/bare_v182b_R0S2_L0_seed777_20260919/gate/best_adapter_v182b.pt` | 11.9 MB | `24355a73fc9bc243` |
| 部署配置（相对路径版） | 由 `components_e1p1.json`、`package_config.json` 整理 | – | – |

- 合计约 450 MB。
- 建议改代码，去掉对 v182b 适配器的依赖。如果不改，这个文件也必须一起发布。

### 1.2 重建模块
- ZPlusM 六通道重建权重：已在 HF `AIGeeksGroup/Nav3R`（`nav3r/model_mvsplat_prior_zplusm.safetensors`，sha `68d30653…`）。
- 只需确认这就是论文表 II 和全部运行使用的版本（运行记录里的 sha 一致），再在模型卡里写明对应关系。

### 1.3 不需要发布的权重
旧部署 P3（`s1_ft_e2`）、身份头、多种子、no-PTv3、远距离补洞校验器。它们已在私有 release `weights-20261004`，论文最终版不使用。

### 1.4 第三方权重（只给链接和 sha，不转存）

| 权重 | 来源 | sha256（前 6 位） |
|---|---|---|
| MTU3D stage1 / stage2 | bigai/MTU3D | `8d0642…` / `cf3dd7…` |
| Sonata | facebook/sonata | `c5ced5…` |
| FastSAM-x | ultralytics v8.4.0 | `752cad…` |
| MVSplat re10k | MVSplat 官方 | `83d0d9…` |
| dinov2-large、clip-vit-large-patch14 | HF 官方 | – |

## 2. GitHub · 公开代码仓库

### 2.1 重建（论文 III-C，表 II）
- STream3R 六通道版本：
  - 视角选择、MVSplat 稀疏视角先验、深度/有效性/置信度提示分支；
  - 训练和评测脚本（来源：`workspace_code/stream3r/` 即 `zplusm_source`）。
- 7–8 月已有公开发布（本地 `github_release_2026080*`），需要核对与论文版本一致。

### 2.2 部署版 Nav3R（导航 + 理解推理）
- **代码根**：`staging/memory_fix_20260921/code/`。
  - 主要文件：`scripts/mtu3d_objectnav_worker.py`、`scripts/run_mtu3d_objectnav_ab.py`、`nav3r/navigation/objectnav_online.py`；
  - `third_party/MTU3D`（修改版，需要列出相对官方 c10335c 的 diff）。
- **运行时补丁**，来自 `P/bare_redo_closedloop_e1p1_20261008_r1/`：

| 文件 | 内容 |
|---|---|
| `redo_runner_entry_v1.py` | 深度与扫描协议、BFIX a+b、C0 |
| `e1p1_worker_entry_v1.py` | 点分支接入 |
| `mh_policy_patch.py` | M5t09 记忆策略 |
| `p1_proposals.py` | 提议、门控与插入 |
| `writeoff_control.py` | 写入控制 |
| `navfix_expected_fp.json` | 重新烘焙的导航网格指纹 |

- **停止规则参数**：`P/bare_redo_confirm_select_20261007_r1/` 中的 `stop_params.json` 和 `confirm_select.json`。
- **建议**：现在的部署是"入口脚本在运行时对 worker 源码做文本替换"。公开版要么合并成一份干净的代码，要么至少附上补丁后实际执行的 worker 源码快照，保证逐字一致地复现。

### 2.3 点分支训练流水线（全部只用训练集）

| 环节 | 位置 | 主要文件 |
|---|---|---|
| 训练采集 | `P/bare_redo_train_capture_20261007_r1/`、`…_sup_20261007_r1/` | `redo_capture_worker_entry_v1.py`、`run_redo_capture_v1.py`、`pick_sup_v1.py` |
| 真值标签 | `P/bare_redo_gt_train_20261007_r1/` | `gt_cloud_v2_1`、`label_v3_x`、`run_gt_full_v2.sh` |
| S1 微调、样本行、校验器、Platt、θ_q 选择 | `P/bare_redo_p1_20261007_r1/` | `run_p1v2_chain_v2_1.sh`、`p1v2_common.py`、`p1v2_1_rows` 及其调用的训练脚本 |
| 记忆策略选择 | `P/bare_redo_m5select_20261007_r1/` | `run_m5select_v2_4.sh`、`mh_eval_v2_3.py`、`m5_common_v2_2` |
| 停止规则选择 | `P/bare_redo_confirm_select_20261007_r1/` | `cf_confirm_eval_v2_2`、`select_stop_params_v2_2`、`export_outcomes_C_v1` |

### 2.4 论文实验复现

| 论文位置 | 位置 | 主要文件 |
|---|---|---|
| 表 III（导航，1000 回合） | `P/bare_redo_closedloop_20261007_r1`（E1）、`P/bare_redo_closedloop_e1p1_20261008_r1`、`P/bare_redo_closedloop_c1000_{E1,e1p1}_20261011_r1` | `selection1000.json`、调度器、validate/compare 脚本；`paper_tables_20261012/paper_nav_tables_v1.py` |
| 表 IV–VI（导航消融） | `P/bare_paper_ablations_20261012_r2`（另有 `paper_abl_build_20261012/`、`paper_ws_bank_20261012/` 的构建脚本） | `run_paper_ablations_v1.py`、`e1p1abl_worker_entry_v1.py`、`p1_proposals_abl.py`、`ablation_arms.json`；`paper_ablation_summary_v1.py`、`insertion_stats_v1.py` |
| 表 I（固定轨迹理解） | `P/bare_und_route_ext360_20261011_r1`（采集）、`P/bare_understanding_actual_clusters_ext360_20261011_r1`（读出）、`P/bare_redo_und_readout_20261007_r1`（依赖） | `run_und_capture_v1_2.py`、`und_capture_worker_entry_v1.py`、`und_support.py`、`label_v3_2`；`run_pipeline.py`、`replay_actual.py`、`score_actual.py`、`ext_common.py`；`r4_proposal_replay_v1_1.py`、`und_readout_common.py` |
| 表 I（主动探索理解） | `P/bare_active_osg_conf360_20261012_r1`、`P/active_redesign_20261012/` | `setup_and_run.py`、`active_capture.py`、`selection360.json`；`score_active_ref_v1.py`、`score_points.py`、`analyze_active_ref_v1.py` |
| 表 IV–V 的理解两列 | `P/bare_und_fixed_abl_ext360_20261019_r1`、`P/bare_und_route_ext360_every_20261019_r1`、`P/bare_und_ext360_rawframes_20261019_r1`、`P/bare_active_und_abl_conf360_20261019_r1` | 只取冻结版本；EVERY 用 v1_1/v1_2 |

### 2.5 预注册（全部公开，体现"先注册后分析"）
各包里的 `PREREG_*.md`、`ADDENDUM_*.md` 及 sha 文件，重点包括：
- 重做闭环与 E1+P1：`PREREG_REDO_CLOSEDLOOP_ZH`、`PREREG_E1P1_ADDENDUM_ZH`、`ADDENDUM_2_STOP_RULE_ZH`；
- P1、θ_q 与记忆策略选择：`PREREG_P1V2_FINAL_ZH`、`PREREG_P1_E1P1_SELECT_ZH`、`PREREG_M5SELECT_FINAL_ZH`；
- 理解实验：EXT360 的两份预注册、`PREREG_ACTIVE_CONF360_ANALYSIS_ZH`；
- 消融：`PREREG_PAPER_ABLATIONS_ZH`、`und_abl_prereg_20261019/`（草稿、定稿 A/B、附录 A2）。

### 2.6 小体量结果数据（放 GitHub 或 HF dataset 均可，约 < 200 MB）
- 回合清单：
  - 导航 `selection1000.json`；
  - EXT360 `selection360.json`（sha `39aa77b2`）；
  - CONF360 `selection360.json`（sha `ca48c262`）；
  - 训练 600 / sup145 清单。
- 逐回合导航结果：E1、Nav3R 和 9 个消融组 × 1000 个回合（仿照 10-04 的 `episode_metrics/*.csv`）。
- 逐状态理解评分：
  - 固定轨迹 `scores_actual_r2` 加 10 个对照组的 `scores/`；
  - 主动探索 `ref_scores_r1` 加 7 个对照组的评分。
- 全部分析 JSON：`table4_e1_vs_e1p1.json`、`ablation_summary_final.json`、`insertion_stats_v1.json`、`report_ext360.json`、`ANALYSIS_CONF360_PRIMARY.json`、`analysis_r1.json`、`ANALYSIS_UND_ABL_CONF360.json`。
- 加一个总脚本：从这些文件重新生成论文表 I、III–VI 的全部数字（`audit_v048_numbers.py` 已经能核对 131 个数字，可以改写成正式脚本）。

### 2.7 环境
`environments/` 下 4 个环境的 conda/pip 清单（10-04 已整理，需按当前环境复核）、habitat-sim 0.3.3、habitat-lab 2c7519b，以及导航网格重新烘焙参数。

### 2.8 不发布
- 冒烟目录、OPS 日志、监督脚本、失败分块；
- 已作废的版本（v1/r1 中被取代的、PTS2、身份头、远距离补洞、噪声与深度失效试点）。这些可以只留在私有档案里。

## 3. Hugging Face · 数据集仓库（可选，先确认 HM3D 协议）

| 内容 | 大小 | 建议 |
|---|---|---|
| 2.6 中的结果数据 | < 200 MB | 可以发布（只有 ID、位姿、指标） |
| 点分支训练采集（写入流、MTU3D 缓存）`bare_redo_train_capture_*` | 13 + 3.1 GB | 由 HM3D 场景生成，**协议允许前不发布**，改为提供采集脚本和校验和 |
| 训练真值点云和标签 `bare_redo_gt_train_20261007_r1` | 5.6 GB | 同上 |
| 错场景供体库 `paper_ws_bank_20261012` | 2.4 GB | 同上 |
| 重建训练与评测帧（63 个 HM3D 场景，外加 7-Scenes、Neural RGB-D） | – | HM3D 部分同上；外部数据集按各自协议，只给获取方式 |
| 真机四足机器人序列 | – | 只有定性用途；如果发布，先做人脸和环境脱敏 |

## 4. 发布前要做的事
1. 去掉绝对路径：现在的脚本依赖 `/mnt/einsia/...` 前缀。
2. 合并运行时补丁（见 2.2），或者附上补丁后的源码快照。
3. 去掉对 v182b 适配器的依赖，或者一起发布。
4. 写 README、模型卡和数据卡：许可证（非商用传递）、sha256 清单、复现步骤。
5. 在干净的机器上做一次复现冒烟：2 个导航回合，结果与记录逐动作一致；再从结果数据重算论文表格。
6. 补一次私有档案提交，覆盖 10-07 之后的全部包和论文 v049。
7. 评审期间保持匿名（见第 0 节）。

## 5. 复现性评估（2026-10-28 补充）：按清单上传后能复现到什么程度

| 层次 | 论文内容 | 按现清单上传后 | 缺口 |
|---|---|---|---|
| A. 从发布的结果重算全部数字 | 表 I、III–VI 及正文统计 | **能，完全一致**（bootstrap 和符号翻转的种子固定；`audit_v048_numbers.py` 已核对 131 个数字） | 需要把核对脚本改成正式的"一键重算"脚本 |
| B1. 用发布的权重重跑重建评测 | 表 II | 基本能。HF 已有 ZPlusM、五通道二值提示模型、测试输入（`nav3r_v030_repro_completion_20260912`） | 清单需写明表 II 和 HF 资产、评测脚本的对应关系；核对重跑数值与 v049 表 II 一致 |
| B2. 用发布的权重重跑导航 | 表 III、表 IV–VI 的导航列 | 能，但需自备 HM3D v0.2 和 ObjectNav-HM3D v2，以及第三方权重 | ① 数值只能近似：GPU 非确定性，本机重跑 720 回合成功与否全部一致，但动作有 1–2% 不同，换 GPU 型号可能更多，统计结论应一致；② 错场景组需要供体库，清单要补**供体库生成脚本和供体回合清单**（复现者需先重跑供体训练回合的采集）；③ 算力约 1,500 GPU job-h |
| B3. 用发布的权重重跑理解 | 表 I，表 IV–V 的理解列 | 能，另需 HM3D-Semantics（val 场景语义标注） | ① 固定轨迹和主动探索都要重新采集路线（我们的帧已删）；② 正文披露的早期预注册读出（−3.93、−10.6、+1.39）和开发面板 +2.39 依赖更早的包，要补进清单：`bare_redo_und_readout_20261007_r1` 的 R4–R6、EXT360 主动探索原 OSG 评分与 `object_choice_review_r2.py`、orig180 面板；③ 算力约 600 GPU job-h |
| C1. 从头重训点分支 | 方法与训练段 | 只能部分复现：脚本齐全，但训练数据（采集、真值）因 HM3D 协议不发布，需用 HM3D train 和 HM3D-Semantics 重新生成（约 100 GPU job-h 加标注） | 训练有非确定性：S1 门槛当时只以 0.5356 对 0.5351 险过，θ_q 选择在 bootstrap 下不稳定。重训的权重和下游数字不会相同，只能期望落在不确定区间内 |
| C2. 从头重训重建模块 | III-C、表 II | **未确认**：7–8 月的公开代码里有训练代码，但我没有核对训练帧（63 个 HM3D 场景、10,267 帧）的渲染脚本和位姿清单是否齐全 | 需要核对后补进清单 |
| D. 真机 | 图 3 | 不能复现（定性，依赖硬件） | 在论文和 README 里说明 |

## 6. 需要补进清单的项
1. **按依赖自动生成完整文件清单。**
   - 第 2 节只列了主要文件。每个实验包都有带 sha 的冻结或构建清单（如 `freeze.json`、`build_manifest*.json`、`BUILD_MANIFEST_*.json`、`components*.json`），应据此导出完整的源文件闭包。
   - 还要附上运行时补丁后实际执行的 worker 源码快照。
2. 错场景供体库的生成脚本与供体回合清单（见 B2）。
3. 早期预注册读出和开发面板所依赖的包（见 B3）。
4. 表 II 与 HF 资产的对应说明，并重跑核对（见 B1）。
5. 重建训练数据的生成脚本与位姿清单（见 C2，先核对是否齐全）。
6. **复现说明**：
   - 必需的外部数据：HM3D v0.2 train/val、HM3D-Semantics、ObjectNav-HM3D v2、7-Scenes、Neural RGB-D；
   - 软件和硬件版本：habitat-sim 0.3.3 headless EGL、驱动、H100；
   - 非确定性的预期，以及"复现成功"的判据，例如结论方向一致且落在 CI 内。
7. **整理现有的公开 HF 仓库**（AIGeeksGroup/Nav3R，2,648 个文件）：
   - 其中有旧版论文（v030）的补充材料，包括已确认为假象的 983 回合结果，以及大量已作废的实验（v179–v191、global_semantic 系列）；
   - 还有 1,884 个 HM3D 回合渲染视频，涉及 HM3D 再分发问题。
   - 新版发布时应标注"已被取代"或移除，避免与论文 v049 混淆。是否删除公开内容由用户决定。

## 7. 第 1 步核对后的更新（2026-11-05）

完整文件清单、一键重算和重建核对见 `reports/release_prep_20261105/README_ZH.md`。本清单第 1–6 节的修正：

- **第 1.1 节追加权重**：R2 点头 `bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt`（1.4 MB，sha `0504e96c`），重训 S1 需要。
- **第 1.3 节更正**：身份头 `bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s777/best_head.pt`（sha `d61896e6`）不是完全无关。Nav3R 运行时不用，但 M5t09 记忆策略的选择用它做 rule-D 代理，复现选择过程需要。
- **第 2 节的文件列表**以 `reports/release_prep_20261105/file_closure/outputs/closure_files.tsv` 为准（1,658 个文件），不再手工维护。
- **第 2.2 节**：补丁后的 worker 快照已经存在（`*/e1p1/patched_worker.py`）。
- **第 2.6 节**：结果数据已生成，见 `reports/release_prep_20261105/repro/bundle/`（11.4 MB）。
- **第 5 节 B1、C2 的结论更新**：按目前公开的内容，表 II 不能重跑，重建模块不能重训。详见 `reports/release_prep_20261105/recon_check/RECON_AUDIT_ZH.md`。
- **第 0 节第 1 条的"双盲"已由作者确认（2026-11-05）。** 评审结束前不公开任何带身份信息的内容。
- GitHub `AIGeeksGroup/Nav3R` 是私有仓库，内含重建代码；第 2.1 节所说的公开发布需要重新确认。
