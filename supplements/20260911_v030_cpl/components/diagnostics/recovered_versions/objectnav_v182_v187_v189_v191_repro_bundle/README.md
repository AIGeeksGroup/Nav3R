# ObjectNav v182 / v187 / v189 / v191 复现包

本目录交付当前候选局部 PTv3 融合路线的代码、配置、预注册、分析程序和轻量证据。模型权重、原始 JSONL 和视频不进入 Git；它们由新远程机直接发布到 Hugging Face：

```text
AIGeeksGroup/Nav3R
└── experiments/objectnav_v182_v187_v189_v191/
```

## 1. 四个版本的关系

四个版本不是四套独立模型：

- **v182**：训练“候选条件化、高分辨率 PTv3 三维记忆”。每个 MTU3D candidate 最多读取 64 个局部点，按 0–0.5、0.5–1.5、1.5–3.0 m 三个壳层组织；点云残差只在冻结 MTU3D layer3 后、layer4 前注入一次。ZPlusM、Sonata/PTv3、MTU3D 主干和原任务头冻结。
- **v187**：冻结 v182 seed123 权重，加入 v183 active-class 安全仲裁和 v186 `defer_commit_until_translation` 重建状态同步，在 66 个 episode 上评估 baseline/correct；另跑 66 条 PTv3 前坐标打乱。
- **v189**：不改权重，冻结同一 v182 seed123，对 v187 的同一 66 个 episode 补齐 raw RGB-D、PTv3-zero、semantic-zero、semantic-shuffle 和三个固定 wrong-scene 对照。
- **v191**：仍不改权重，在同 14 个场景增加 320 个新 episode，评估 baseline/correct/raw RGB-D，并和 v187 的 66 条合并成 386 条结果。

在线 v187/v189/v191 使用的都是 v182 seed123 adapter，SHA256：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

v183、v186、v189 和 v191 没有重新训练 adapter；它们分别改变安全仲裁、重建状态同步、因果对照和样本规模。

## 2. 主要结果

### v182 离线 official-HM3D-train scene-disjoint 门控

29 个 held-out-train 场景、1,758 条 selection decision，三种子均值：

| 指标 | 冻结 MTU3D | v182 correct | 增益 |
|---|---:|---:|---:|
| Ground | 37.8271% | 38.4718% | +0.6447 pp |
| Joint | 31.5131% | 32.0820% | +0.5688 pp |
| online-action proxy | 27.4744% | 28.1001% | +0.6257 pp |

三个种子的 online-action proxy 都是正增益。该结果是 checkpoint-selection/held-out-train 证据，不是 Habitat 闭环 SR。

### v187 在线 66 episode

| 指标 | Baseline | Correct ZPlusM | 差值 |
|---|---:|---:|---:|
| SR@0.10 | 13.64% | 19.70% | +6.06 pp |
| SR@0.25 | 39.39% | 60.61% | +21.21 pp |
| SPL@0.25 | 0.09282 | 0.15780 | +0.06498 |
| SoftSPL | 0.15886 | 0.18099 | +0.02213 |
| 最终 DTG | 2.768 m | 2.379 m | -0.388 m |

SR@0.25 和 SPL@0.25 的场景聚类 bootstrap 95% CI 下界均大于 0。正确点云相对坐标打乱的 SR@0.25 为 `+22.73pp`，SPL@0.25 为 `+0.06696`。

### v189 因果面板

v189 复用 v187 baseline/correct/coordinate，并新增 7×66 个对照视频。PTv3-zero 与 baseline 逐项一致；correct 的 SR@0.25 为 60.61%，raw RGB-D 为 42.42%，三个 wrong-scene 分别为 40.91%、45.45%、40.91%。完整逐 episode 比较见 `evidence/v189_ablation66/analysis.json`。

### v191 扩大在线测试

320 个新 episode 的主结果：

| 指标 | Baseline | Correct ZPlusM | Raw RGB-D | Correct−Baseline |
|---|---:|---:|---:|---:|
| SR@0.25 | 41.88% | 52.50% | 41.25% | +10.63 pp |
| SPL@0.25 | 0.09036 | 0.12380 | 0.08950 | +0.03345 |
| SoftSPL | 0.14552 | 0.16436 | 0.14679 | +0.01884 |
| 最终 DTG | 3.114 m | 2.769 m | 3.128 m | -0.344 m |

SR@0.25、SPL@0.25、SoftSPL 和最终 DTG 的场景聚类 95% CI 都支持 correct 优于 baseline；correct 也显著优于 raw RGB-D。合并 v187 的 66 条后，完整 386 条的 SR@0.25 为 41.45%→53.89%，即 `+12.44pp`。

## 3. GitHub 目录

```text
code_snapshot/nav3r/                 v182/v183 及依赖的第一方代码快照
code_snapshot/scripts/               正式 staging 的依赖完备净化快照
code_snapshot/third_party/MTU3D/     MTU3D layer3→layer4 hook 对应文件
historical_sources/v187/             按预注册 SHA 恢复的 v187 正式入口源码
historical_sources/v189/             按预注册 SHA 恢复的 v189 正式分析器
launchers/v189_*/                    v189 预注册、启动、分析和测试
launchers/v191_*/                    v191 selection、预注册、启动、分析和测试
evidence/v182_offline/               三种子训练报告和聚合
evidence/v187_online66/              66 条主结果、坐标对照及中文报告
evidence/v189_ablation66/            全因果面板轻量结果
evidence/v191_full386/               320/386 条分析、审计和中文报告
paths.env.example                    外部资源路径模板
release_manifest.json                权重 SHA、条件规模和预期视频数
verify_release.py                    本地代码/HF 下载包完整性检查
audit_hf_release.py                  Hub 路径/大小/LFS SHA 在线审计
hf_online_audit_20260824.json        revision ad2226d 的在线验收结果
hf_current_full_audit_20260831.json  2026-08-31 再次完成的 Hub 全量验收
AUTHENTICITY_RECOVERY_MANIFEST.json  原始远程目录、权重、源码和视频恢复审计
ORIGINAL_ANALYSIS_REPLAY_AUDIT.json  四份正式 analysis.json 的字节级回放审计
code_provenance.json                 正式 SHA、发布 SHA 与兼容超集边界
REPRODUCIBILITY_AUDIT.md             面向论文复现的完整性审计
```

`code_snapshot/scripts/run_mtu3d_objectnav_ab.py` 已恢复为 v187/v189/v191 预注册时的正式版本，SHA256 为 `17ad9d...e288`；`historical_sources/v187/` 保留同一份历史原件，另有运行日生成的 CPython 3.9 bytecode 作为辅助证据。恢复方法是从仍存的后续版本中只反向撤销两处 VLN-CE-only 修改，恢复结果精确命中预注册 SHA。

v189 需要区分两份分析器：`historical_sources/v189/` 是命中预注册 SHA `cd29d8...386d` 的正式原件；`launchers/v189_*/` 是实际用于复算的修订版 `0b2b6f...6a05`。正式原件预期 `action_trace[].action_id`，但实际记录写入的是 `action_trace[].action`，因此修订版只增加了该输入字段兼容，不改变模型输出、样本、指标、阈值或门控。修订版对原始数据重算出的 `analysis.json` 与正式归档文件 SHA256 完全一致。详情见 `code_provenance.json`。

## 4. Hugging Face 目录

```text
experiments/objectnav_v182_v187_v189_v191/
  README.md
  SHA256SUMS
  release_manifest.json
  v182_offline/
    task_adapter_v132/
    source_seed{42,123,777}/
    final_seed{42,123,777}/
    aggregate/
    training_contract/        # selection/teacher/audit，不含 117 GB 可再生缓存
  v187_online66/
    main/                     # 66 baseline + 66 correct
    coordinate/               # 66 coordinate-shuffle
    reports/
  v189_ablation66/
    runtime/                  # 7×66 新对照
    reports/
  v191_full386/
    fresh320_runtime/         # 320 baseline + correct + raw RGB-D
    reports/
  shared_inputs/
    wrong_scene_bank_safe_v49.jsonl
    v182_heldout_active_class_risk_analysis.json
    v187_identity_fresh66_selection.json
    v191_fresh320_selection.json
    formal_v30_heldout386_selection.json
```

HF 包不包含 HM3D GLB/navmesh、ObjectNav-v2 官方 episode、MTU3D/Sonata/FastSAM/MVSplat 公共权重，也不包含 117 GB 的 v177 中间点记忆缓存。该缓存并未丢失：它仍在新远程机的原始目录中，包含 6,607 个文件、其中 5,877 个 `.pt`；恢复索引见 `AUTHENTICITY_RECOVERY_MANIFEST.json`。它是可由公开 episode、已授权 HM3D 与本仓库采集代码重新生成的中间产物，因此不必上传到 Git 或下载到本机。

## 5. 环境和外部资源

需要 Linux、CUDA、Habitat-Sim、PyTorch、MTU3D、Sonata/PTv3，以及有权取得的：

- HM3D/HM3D-Semantics 场景和 navmesh；
- HM3D ObjectNav-v2 episode；
- MTU3D Stage-1 与 OVON Stage-2 checkpoint；
- Sonata/PTv3、ZPlusM、MVSplat、FastSAM 权重。

复制路径模板：

```bash
cp eval/objectnav_v182_v187_v189_v191/paths.env.example .env.v182_v191
source .env.v182_v191
```

下载本实验包：

```bash
hf download AIGeeksGroup/Nav3R \
  --include 'experiments/objectnav_v182_v187_v189_v191/**' \
  --local-dir "$NAV3R_HF_ROOT"
```

## 6. 复算已有数据

不启动 Habitat 即可从 HF 下载的逐 episode 记录复算指标：

```bash
python launchers/v189_v187_full_ablation66_20260824/analyze_objectnav_v189_v187_full_ablation66.py \
  --help

python launchers/v191_v187_full386_20260824/analyze_objectnav_v191_full386.py \
  --help
```

启动完整闭环时，先把原始 launcher 中的 `root`/`code` 指向本地路径，保持 selection、模型 SHA、传感器、24 次无目标初始扫描、GGF 参数和 `defer_commit_until_translation` 不变。推荐先运行 launcher 的 preflight，再运行正式条件。

原 launcher 中的 `wrong_bank`、`mechanism`、`selection` 和 `full_selection` 应分别映射到 HF 包的 `shared_inputs/`；这些是固定实验输入，不属于需另行下载的 HM3D 公共资产。

## 7. 验收

代码和轻量证据：

```bash
python eval/objectnav_v182_v187_v189_v191/verify_release.py
python -m compileall -q eval/objectnav_v182_v187_v189_v191/code_snapshot
```

下载 HF 包后：

```bash
python eval/objectnav_v182_v187_v189_v191/verify_release.py \
  --hf-root "$NAV3R_HF_ROOT/experiments/objectnav_v182_v187_v189_v191"
```

验收必须确认三套最终权重 SHA、v187/v189/v191 视频数量、所有 chain/video audit 状态、逐 episode 身份配对和 v191 的 320/386 汇总都一致。

2026-08-31 的恢复验收还使用原始远程 JSONL 重新运行了 V187 main、V187 coordinate、V189 和 V191 四个分析器；四份输出均与归档 `analysis.json` 逐字节一致，详见 `ORIGINAL_ANALYSIS_REPLAY_AUDIT.json`。
