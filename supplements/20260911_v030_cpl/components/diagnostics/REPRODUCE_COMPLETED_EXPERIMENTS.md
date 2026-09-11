# 已完成实验复现入口

本文件只覆盖截至 2026-09-01 已经完成的实验。E2 clean r2 已完成；E3 peak-memory profiling 和 E4 smoke/formal 尚未执行，不应从本目录推断其结果。E3 的 archived-log latency 已随 E0 完成。

## 1. 本地目录结构

```text
new_experiments_20260831/
├── code/                       分析、审计和已冻结 launcher
├── configs/                    selection、预注册及有记录的协议修订
├── recovered_versions/         v182/v187/v189/v191 真实性恢复包
├── results/                    轻量 JSON/CSV；不含大原始轨迹
├── tables/                     可直接用于论文校对的表
├── reports/                    中文报告与真实性审计
├── remote_assets/              权重、轨迹、视频、数据的远程路径和 SHA256
└── LOCAL_DELIVERY_MANIFEST.tsv 本地文件逐项 SHA256 清单
```

## 2. 最快验收

在 PowerShell 中：

```powershell
$root = 'D:\Desktop\Nav3R\paper\icra2027\versions\v011\new_experiments_20260831'
python "$root\recovered_versions\objectnav_v182_v187_v189_v191_repro_bundle\verify_release.py"
python "$root\code\build_completed_delivery_summary.py"
python -m compileall -q "$root\code"
```

第一条验证恢复包的代码与轻量证据，第二条从冻结 JSON 重新生成阶段总表，第三条验证 Python 源码可编译。

## 3. 下载/挂载外部资产

权重、原始轨迹和视频不在本机目录中。路径和哈希见：

```text
remote_assets/REMOTE_ASSET_MANIFEST.tsv
remote_assets/manifests/*.json
```

公开发布的 v182/v187/v189/v191 大资产可按恢复包 README 的说明从 Hugging Face 下载：

```bash
hf download AIGeeksGroup/Nav3R \
  --include 'experiments/objectnav_v182_v187_v189_v191/**' \
  --local-dir "$NAV3R_HF_ROOT"
```

然后执行：

```bash
python recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/verify_release.py \
  --hf-root "$NAV3R_HF_ROOT/experiments/objectnav_v182_v187_v189_v191"
```

HM3D、HM3D-Semantics、ObjectNav-v2 episode、MTU3D、Sonata/PTv3、ZPlusM、MVSplat 和 FastSAM 等公开或受许可资源不随本包重新分发。

## 4. 重新生成阶段汇总

```bash
python code/build_completed_delivery_summary.py
```

输出：

```text
results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json
```

脚本从 v182、v187、v189、v191、E0、E1、E2、E5 的机器 JSON 读取数字，并在 `evidence_provenance` 中记录每个输入的相对路径、大小和 SHA256。

## 5. E0：从 v191 原始记录重算 STOP-aware 指标

在 H100-1 上设定：

```bash
SUPPLEMENT_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/icra2027_v011_new_experiments_20260831
V191_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824

python "$SUPPLEMENT_ROOT/code/analyze_stop_latency_e0.py" \
  --root "$V191_ROOT" \
  --selection "$SUPPLEMENT_ROOT/configs/v191_fresh320_selection.json" \
  --output-json /tmp/e0_stop_latency_replay.json \
  --output-csv /tmp/e0_stop_latency_replay.csv \
  --bootstrap-samples 100000
```

将新 JSON 与 `results/e0_stop_latency/e0_stop_latency_analysis.json` 比较。输入原始 JSONL 的逐文件 SHA、大小和行数已嵌入该正式 JSON 的 `input_provenance`。

## 6. E1：重新分析 no-v183 单变量实验

```bash
SUPPLEMENT_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/icra2027_v011_new_experiments_20260831
CONTROL_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823/correct
TREATMENT_ROOT="$SUPPLEMENT_ROOT/results/e1_no_v183_formal_disjoint_pairs_r1/treatment"

PYTHONPATH="$SUPPLEMENT_ROOT/code" python "$SUPPLEMENT_ROOT/code/audit_analyze_e1_e2.py" \
  --experiment e1_no_v183 \
  --treatment-root "$TREATMENT_ROOT" \
  --control-root "$CONTROL_ROOT" \
  --selection "$SUPPLEMENT_ROOT/configs/v187_identity_fresh66_selection.json" \
  --indices 0-65 \
  --output-json /tmp/e1_no_v183_replay.json \
  --output-csv /tmp/e1_no_v183_replay.csv \
  --bootstrap-samples 100000
```

正式远程目录的 98 个文件、66 条记录和 66 个视频由 `remote_assets/manifests/e1_no_v183_formal_disjoint_pairs_r1_inventory.json` 逐文件约束。

## 7. E2：重新分析 every-observation 单变量实验

```bash
SUPPLEMENT_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/icra2027_v011_new_experiments_20260831
CONTROL_ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823/correct
TREATMENT_ROOT="$SUPPLEMENT_ROOT/results/e2_every_observation_formal_disjoint_pairs_r2/treatment"

PYTHONPATH="$SUPPLEMENT_ROOT/code" python "$SUPPLEMENT_ROOT/code/audit_analyze_e1_e2.py" \
  --experiment e2_every_observation \
  --treatment-root "$TREATMENT_ROOT" \
  --control-root "$CONTROL_ROOT" \
  --selection "$SUPPLEMENT_ROOT/configs/v187_identity_fresh66_selection.json" \
  --indices 0-65 \
  --output-json /tmp/e2_every_observation_replay.json \
  --output-csv /tmp/e2_every_observation_replay.csv \
  --bootstrap-samples 100000
```

配对 action/decision 分叉复算直接读取正式 `analysis.json` 中已经 pin 的 raw JSONL 路径与 SHA：

```bash
python "$SUPPLEMENT_ROOT/code/analyze_e2_action_divergence.py" \
  --analysis "$SUPPLEMENT_ROOT/results/e2_every_observation_formal_disjoint_pairs_r2/analysis.json" \
  --output /tmp/e2_action_divergence_replay.json
```

正式远程目录的 100 个文件、66 条记录和 66 个视频由 `remote_assets/e2_every_observation_formal_disjoint_pairs_r2_inventory.json` 逐文件约束。第一轮 r1 的 48/66 失败目录和隔离诊断仍单独保留，不能与 r2 拼接。

## 8. v182/v187/v189/v191 原实验复算

恢复包内有独立说明：

```text
recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/README.md
recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/REPRODUCIBILITY_AUDIT.md
recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/code_provenance.json
recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/ORIGINAL_ANALYSIS_REPLAY_AUDIT.json
```

其中 `ORIGINAL_ANALYSIS_REPLAY_AUDIT.json` 记录了利用远程原始 JSONL 对 v187 main、v187 coordinate、v189 和 v191 四个分析器的重放结果；四份输出与归档 analysis.json 字节级一致。

完整 Habitat 闭环启动前，必须保持以下协议字段不变：selection identity、模型 SHA、传感器参数、无目标信息初始扫描、扫描动作计数、GGF 参数、v183 仲裁和 v186 `defer_commit_until_translation` 状态提交策略。任何修改都应创建新的预注册实验，而不能覆盖原版本。

## 9. E2/E3/E4 的边界

- E2 正式性能结果只能使用 clean r2 的 66/66；r1 的 48/66 禁止性能复算或删掉失败样本后比较。隔离诊断只证明两种 schedule 能在该 identity 上形成首缓存并进入首动作。
- E3 必须拆分理解：v191 archived-log latency 已有正式数值；12×2 paired peak-memory 只有代码、selection 和预注册，没有显存/RSS 正式数值。
- E4 只有代码、selection、预注册、环境和准备资产，没有 confidence intervention 正式数值。
- `REMOTE_ASSET_MANIFEST.tsv` 中的 `pending` 是显式未完成状态，不是缺文件或零结果。

## 10. 结果查阅顺序

1. `reports/COMPLETED_EXPERIMENTS_DELIVERY_REPORT_ZH_20260831.md`
2. `results/COMPLETED_EXPERIMENTS_SUMMARY_20260831.json`
3. `reports/CLAIM_EVIDENCE_CHECK.md`
4. `reports/FINAL_DELIVERY_AUDIT.md`
5. 具体 E0/E1/E2/E5 报告与原始恢复包
