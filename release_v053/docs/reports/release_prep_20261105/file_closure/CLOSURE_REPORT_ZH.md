# 文件闭包报告（论文 v049，2026-11-05）

## 1. 方法

`closure_roots.json` 显式列出每部分论文结果依赖的实验包，`build_file_closure.py` 从这些根出发：

1. 枚举源文件，记录大小和 sha256；批量输出目录（`runs/`、帧、点云等）只汇总，不逐个列出。
2. 提取活代码和配置引用的路径与包名。Python 用 AST 取字符串常量，注释和文档字符串不算；已作废配置、测试、冒烟目录算"历史引用"，不算活引用。
3. 把冻结清单里记录的每对"路径 + sha256"与当前文件比较。记录的 sha 在闭包任何位置存在，就算来源成立。
4. 从部署入口做静态 import 追踪，区分实际运行的代码和历史脚本。

**完整性判据**：每条活引用要么在闭包内，要么属于 `closure_roots.json` 定义的某一类外部项。**未分类活引用必须为 0。**

## 2. 结果

| 目标 | 文件数 | 大小 | 说明 |
|---|---|---|---|
| github | 1,658 | 约 63 MB | 代码 803、配置 603、文档 129、预注册 123 |
| results_bundle | 80 | 2.2 MB | 分析、汇总类 JSON |
| hf_or_private | 9 | 452 MB | 权重，逐个决定（见第 4 节） |
| private_only | 771 | 11 MB | 运维记录、部署入口不可达的历史脚本 |
| exclude | 5,675 | 9.5 GB | 数据文件，不发布 |

- `closure_files.tsv` 每行一个文件：路径、所属论文部分、类型、发布目标、大小、sha256、说明。
- 批量输出目录 175 个、约 98.5 GB，只汇总在 `bulk_dirs.tsv`。
- 代码根 605 个 Python 文件里，只有 **95 个**能从部署入口到达。其余标为 private_only。
- 外部引用共 2,993 条路径，**未分类活引用 0**：

| 类别 | 路径数 | 处理 |
|---|---|---|
| wrong_scene_maps | 1,212 | HM3D 派生图，由 `build_ws_bank_v1.py` 和 `ws_catalog.json` 重建 |
| run_output | 1,482 | 运行输出，由结果包覆盖或重新生成 |
| external_dataset | 183 | 复现者自行获取（HM3D、HM3D-Semantics、ObjectNav-HM3D v2） |
| no_live_reference | 77 | 只有文档或历史文件提到 |
| lineage_record | 20 | 冻结记录里的来源字符串，运行时不读 |
| not_used_by_paper_arms | 7 | 论文之外的组配置，或旧 S1 门控基线 |
| environment、external_weights、package_reference、not_a_path | 12 | 环境、第三方权重、整包引用、非路径文本 |

## 3. 冻结 sha 核对

共 8,651 项：6,726 项在原位匹配，1,884 项在闭包其他位置找到（同一文件的副本）。其余：

**23 项不匹配，全部有据可查：**

| 项数 | 位置 | 原因 |
|---|---|---|
| 12 | `bare_redo_closedloop_20261007_r1/package_config_superseded_*` | 已作废的配置，文件名已标明 |
| 4 | `bare_understanding_actual_clusters_ext360_20261011_r1` | 其中 2 项是 `score_actual.py`（`c9a6ad5a`→`a789d580`）：**附录 2 记录的改动**，在评分到该状态前写定，把一条断言改成过滤，只影响 1 个状态；另外 2 项是冒烟阶段的旧冻结记录 |
| 2 | `bare_redo_train_capture_20261007_r1/sha256_prereg_redo_capture.txt` | 全量采集前的独立审查修正；`..._v2.txt` 记录的正是当前 sha（`5ab0be69`、`b705237f`） |
| 2 | `bare_active_osg_conf360_20261012_r1/provenance_ext360/freeze.json` | 冒烟目录的配置，属历史记录 |
| 1 | `bare_und_route_ext360_every_20261019_r1/build/build_manifest_every_v1.json` | 打补丁前的清单；最终清单记录的是 `e94e06e5` |
| 1 | `bare_e7x_understanding144_20260929_r1/package_config.json` | 旧包的来源字段，运行时不读 |
| 1 | `staging/.../runtime_v169_preregistration.json` | 8 月的旧脚本，部署入口不可达 |

**17 项未解析**：说明文字（如 "lines 62-65"）、第三方权重的相对名、已滚动的校验文件名，都不是缺失文件。**1 项超过哈希上限**：`zplusm/checkpoints/model.safetensors`，已单独计算 sha，为 `68d30653…`，与 HF 一致。

## 4. 相比 10-28 清单新查出的依赖

| 依赖 | 大小 | 用途 |
|---|---|---|
| R2 点头 `bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt`（`0504e96c`） | 1.4 MB | **S1 微调的初始化**（`--head-init`），重训必需；只用了 S2 训练场景 |
| 身份头 `bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s777/best_head.pt`（`d61896e6`）及 θ_D 文件、`f3_head_infer.py` | 0.8 MB | **M5t09 记忆策略选择**的 rule-D 代理；Nav3R 运行时不加载，只有复现选择过程才需要 |
| `score_points.py`、`replay_clusters.py`、`extract_gt_boxes.py` 和 `gt_boxes_glb_v3` | 约 5 MB | 理解实验的评分器和真值框 |
| `physbench_understanding_long_history_v2` 的 `source/`、`overlay/`、`assets/evaluation_scene_root` | 约 1 MB | 语义支撑模块（sha 固定）和验证场景语义配置 |
| `paper_ws_bank_build_20261012/build_ws_bank_v1.py`、`ws_catalog.json` | 小 | 错场景供体库的构建脚本和供体清单 |
| 回合选择链 `selection983`、`selection1000`、`selection36`、`selection144`、`make_e7x_package.py`、`bare_v182b_scene_split_S2` | 小 | 选择文件的来源和训练场景划分 |
| `params_half0.json`、`bare_e5x_panel66` 和 `bare_e7x_understanding144` 的 `package_config.json` | 小 | 分半统计的场景划分；运行时读取的模板 |

**部署 worker 快照**：不需要新生成，`bare_active_*/e1p1/patched_worker.py` 和各包 `tests/dryrun*` 已保存补丁后实际执行的源码。

**最终权重**（已验证 sha）：`best_backbone.pt`（`b3a40f6c`）、`best_pointsem.pt`（`7fd17f6e`）、`verifier_mlp_hand_ptv3.pt`（`0fd7856a`）、`calibration.json`（`bc3bfb39`）、`theta_q_e1p1.json`（`e0cfa977`）、`best_adapter_v182b.pt`（`24355a73`）。权重列表里的另外 3 个 `*_STUB`、`tests/` 下的文件是测试替身，不发布。

## 5. 局限

- import 追踪是静态的。动态加载可能漏掉，要在干净环境跑一次才算最终验证。
- 发布目标按文件名规则判定，公开前还要人工过一遍 `github` 类别（1,658 个文件），尤其是绝对路径和内部信息。
- `exclude` 里的 9.5 GB 数据未逐一审查，只按类型排除。
