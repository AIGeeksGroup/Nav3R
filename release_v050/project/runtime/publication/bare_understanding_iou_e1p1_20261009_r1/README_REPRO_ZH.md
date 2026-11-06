# 复现与核验入口

先读 `FINAL_REPORT_ZH.md`。正式结果是 `results/summary.json`，不是历史 `STATUS_ZH.md` 的启动状态。本轮是固定Oct7导航+3.86pp部署的同状态理解评测，结果包含退化；无需重训。

## 目录和依赖

远程根目录：

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
```

以下路径均相对该根目录：

| 内容 | 路径 |
|---|---|
| 本轮完整包 | publication/bare_understanding_iou_e1p1_20261009_r1 |
| 固定原回放代码/配置 | publication/bare_redo_und_readout_20261007_r1 |
| 原状态采集、GT观测、inflow及完成凭据 | publication/bare_redo_und_route_20261007_r1 |
| 固定S1/pointsem/verifier权重 | publication/bare_redo_p1_20261007_r1/runs |
| 原P1代码 | publication/bare_depthspin_rerun_20261006_r1/p1_proposals.py |
| 原部署代码根目录 | staging/memory_fix_20260921/code |
| 完整HM3D语义网格/配置 | publication/physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root |
| Python环境 | physbench_envs/envs/physbench-objectnav-mtu3d/bin/python |

原`components.json`中各依赖均有绝对路径与SHA。`components_e1p1.json`记录最终部署设置，回放导出配置本身不等于最终门控。`receipt_bundle_v1.json`收集冻结、烟测和完成状态；`MANIFEST_SHA256_v1.json`覆盖65个关键源/结果文件及36场景GT。

本地包按用户要求不包含数据或权重，**不是脱离远程依赖即可启动的单一安装包**。当前新机保留完整源数据和运行环境，可依据这些路径复现和核验；迁移到别的机器时还需取得公开HM3D资源、对应冻结权重和原采集包，并按SHA核验，不能只复制本地报告文件夹就宣称全部依赖齐全。

## 只核验既有结果（不会重跑或覆盖）

1. 读取 `full_status.json`，应为 `full_replay_complete_ready_scoring`，180回合、1461部署决策、1010面板状态。
2. 读取 `scores_full_v2/scorer_freeze.json`，核对panel、部署sidecar、GT框及代码SHA。
3. 核对 `scores_full_v2/summary.json` 与 `state_metrics.jsonl`：661有目标状态用于定位；全部1010状态用于检测。
4. 核对 `scores_verification_v1/verification.json`：独立IoU误差0，Acc0.25 rescue14/harm28，Acc0.50 rescue11/harm47。
5. 按 `MANIFEST_SHA256_v1.json` 用SHA256校验实际远程文件，不仅查看摘要。

## 重新运行评分

`score_full_v2.py`仅CPU依赖Python、NumPy和本地`metrics_v1.py`。它要求本包原完整GT框、panel、部署sidecar和冻结凭据。代码拒绝覆盖已存在的 `scores_full_v2`。

应将本包代码和所需输入放到一个**全新的兄弟复现目录**，以只读链接提供已有输入（源目录不动）；不链接已存在的输出目录。评分脚本使用脚本所在目录作为HERE。之后执行：

```bash
PY=/完整runtime路径/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
"$PY" -B -c 'import score_full_v2; print(score_full_v2.selftest())'
"$PY" -B score_full_v2.py
"$PY" -B verify_scores_v1.py
```

在相同输入与依赖下，应复现summary数值（浮点最后位容许机器差异）。独立核验也拒绝覆盖已有 `scores_verification_v1`。脚本的原绝对依赖与兄弟原源目录必须保持或通过只读路径映射提供。

## 从点云原始增量重新回放

全新兄弟复现目录内放入代码、GT通过状态、panel、两项烟测凭据和冻结指标文档。完整GT提取脚本为 `gt_glb_v3.py`；本地`gt_glb_v1.py`是早期文件命名，**正式复现一律使用gt_glb_v3及其SHA**。原失败提取与评分v1不应作为正式产出。

`run_full_v1.py`先验收烟测并冻结SHA，然后在GPU5余量至少4200MiB时启动共享回放；输出目录必须不存在，不能在本轮原目录再次运行它。示意：

```bash
"$PY" -B run_full_v1.py
```

也可在新目录独立运行回放，但必须保留原配置和部署审计，不以绕开验收方式生成“正式成绩”：

```bash
CUDA_VISIBLE_DEVICES=5 "$PY" -B replay_deployment_v1.py \
  --components ../bare_redo_und_readout_20261007_r1/components.json \
  --out ./replay_full_r1
```

回放代码固定原R4源SHA，逐决策导出native和实际P1时序读出。GPU4/6/7的原Habitat保留限制不绕过；不能因新目录而无视资源 guard。无完整回放与1010状态验收，不进入正式评分。

## 关键文件

- `replay_deployment_v1.py`：只读仪器化、精确时序P1读出。
- `run_full_v1.py`：全量回放控制与验收。
- `gt_glb_v3.py`：完整语义GLB实例框提取与坐标验收。
- `prepare_panel.py`：状态/GT来源冻结。
- `metrics_v1.py`：3D IoU、逐类AP匹配与积分。
- `score_full_v2.py`：正式1010状态评分、maxDet100、10000次场景bootstrap。
- `verify_scores_v1.py`：独立角点IoU重算、rescue/harm诊断。
- `score_full_v1.py`与`SCORING_FIX_R2_ZH.md`：失败原因和修复记录，保留但不作为正式评分入口。
- `results/summary.json`、`per_scene.json`、`paired_episode.json`：可查看的小型结果摘要，全部比例以0–1存储。

原始逐状态 `state_metrics.jsonl`、点云/GT/权重留远程，不下载到本机。这里的复现说明不承诺已向GitHub/HuggingFace发布；本轮没有执行任何公开上传。
