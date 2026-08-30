# V182 / V187 / V189 / V191 增量复现订正包（2026-08-31）

本目录是对既有 `eval/objectnav_v182_v187_v189_v191/` 的**增量订正**。旧目录、旧提交和原始结果均未修改。本包解决新远程环境中的运行时设备边界问题，并记录四个版本的真实小样本复现；它不重写历史效力结果，也不包含 HM3D、模型权重、原始 JSONL 或视频。

机器可读总判定见 [`REPRODUCTION_CONFIRMATION_20260831.json`](REPRODUCTION_CONFIRMATION_20260831.json)，完整中文说明见 [`docs/V182_V187_V189_V191真实性与可复现资产恢复报告_20260831.md`](docs/V182_V187_V189_V191真实性与可复现资产恢复报告_20260831.md)。

## 结论

四个版本均已确认：

| 版本 | 本轮实际执行 | 判定边界 |
|---|---|---|
| V182 | official HM3D train 上 2 个真实 optimizer step | 验证训练数据、layer3→4 注入、梯度、冻结与 PTv3-zero；不作为正式效力复算 |
| V187 | baseline、correct 各 1 个完整 Habitat episode | 两条均与历史核心指标、动作和离散决策一致 |
| V189 | coordinate、PTv3-zero 各 1 个完整 Habitat episode | 两条均与历史行为一致；另保留一条长轨迹分叉作为负面证据 |
| V191 | baseline、correct、raw RGB-D 各 1 个完整 Habitat episode | 三条均与历史行为一致 |

V187/V189/V191 的点云组都实际加载了同一 V182 seed123 adapter：

```text
39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
```

正式论文指标仍来自旧目录和 Hugging Face 中冻结的完整实验：V182 三种子离线、V187 66 episode、V189 66×7 对照、V191 fresh320/full386。这里的 7 条在线小样本只回答“代码、权重和闭环能否在当前主机真实跑通并复现历史行为”。

## 为什么需要补丁

当前主机上，Habitat EGL 渲染和 MTU3D/PTv3 worker 共用同一物理 GPU 时，第一次模型 CUDA 决策后可能出现陈旧 RGB 帧。旧 chain/video audit 不能充分识别这一情况。补丁 [`patches/v187_split_render_worker_gpu.patch`](patches/v187_split_render_worker_gpu.patch) 仅允许把 worker 与 Habitat 渲染放在两张可见 GPU：

```bash
export OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=5,6
export OBJECTNAV_V26_HABITAT_GPU_INDEX=1
```

此例中 worker 使用第一张可见卡（物理 GPU5），Habitat 使用第二张（物理 GPU6）。补丁不改变模型、权重、输入数据、动作、损失、阈值或随机种子。

正式 runner/worker 仍保持原 SHA：

```text
run_mtu3d_objectnav_ab.py   17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288
mtu3d_objectnav_worker.py   9a5ee91d3c55d8cab17d83b12d9d69a4e83a40ca004cee4d02573d9bfd8e4e79
```

## 目录

```text
README.md
REPRODUCTION_CONFIRMATION_20260831.json
verify_recovery.py
patches/
  v187_split_render_worker_gpu.patch
scripts/
  run_*executed.sh                 # 本轮实际执行的字节副本
  run_*.sh                         # 仅增加路径环境变量的便携副本
  compare_historical_reproduction.py
  diagnose_historical_decision_drift.py
evidence/
  v182_offline_gate_smoke_r1_20260831/
  v187_*/ v189_*/ v191_*/          # 仅轻量 JSON/TXT，不含 records、视频和权重
docs/
```

## 验收本包

在仓库根目录执行：

```bash
python eval/objectnav_v182_v187_v189_v191_recovery_20260831/verify_recovery.py
```

验收会检查：

1. 所有 JSON 可解析、Python 脚本可解析；
2. V182 smoke 的 5 项关键审计通过；
3. 7 条在线确认轨迹的 smoke 与历史行为审计均通过；
4. R16 分叉轨迹被保留且不能误计为通过；
5. 脚本和补丁 SHA 与 manifest 一致；
6. 本目录没有 `.pt/.pth/.ckpt/.mp4/.jsonl` 大资产。

## 在原 H100 恢复目录重跑

依赖路径可通过以下环境变量覆盖：

```bash
export NAV3R_OBJECTNAV_ROOT=/path/to/physbench_nav3r_objectnav
export NAV3R_OBJECTNAV_RUNTIME="$NAV3R_OBJECTNAV_ROOT/runtime"
export NAV3R_OBJECTNAV_RECOVERY="$NAV3R_OBJECTNAV_RUNTIME/publication/recovery_v182_v191_20260831"
```

先把 split-device patch 应用到恢复出的正式代码树，再按 manifest 中的 worker/render GPU 映射运行。示例：

```bash
release_repo=/path/to/Nav3R
cd "$NAV3R_OBJECTNAV_RECOVERY/code/v187_formal/code"
git apply "$release_repo/eval/objectnav_v182_v187_v189_v191_recovery_20260831/patches/v187_split_render_worker_gpu.patch"

export OBJECTNAV_RECOVERY_CODE_ROOT="$NAV3R_OBJECTNAV_RECOVERY/code/v187_formal/code"
export OBJECTNAV_RECOVERY_ONLY_CONDITION=correct
export OBJECTNAV_RECOVERY_INDICES=0
export OBJECTNAV_RECOVERY_GPU=5
export OBJECTNAV_RECOVERY_ROOT="$NAV3R_OBJECTNAV_RECOVERY/smoke_reproduction/my_v187_correct"
export OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=5,6
export OBJECTNAV_V26_HABITAT_GPU_INDEX=1
bash "$release_repo/eval/objectnav_v182_v187_v189_v191_recovery_20260831/scripts/run_objectnav_small_reproduction_h100.sh" v187
```

随后使用 `compare_historical_reproduction.py` 将新 records 与冻结历史 records 按 `identity_sha256` 比较。行为门槛包括核心指标、动作序列、离散决策、`1e-5 m` 目标位置容差和扫描接受序列；连续 logits 的差异由 `diagnose_historical_decision_drift.py` 单独披露。

## 大资产

本包只提交代码和轻量审计。完整权重、正式逐 episode records 与视频位于：

- Hugging Face：<https://huggingface.co/AIGeeksGroup/Nav3R/tree/main/experiments/objectnav_v182_v187_v189_v191>
- 新远程恢复索引：`runtime/publication/recovery_v182_v191_20260831/`

HM3D/HM3D-Semantics、ObjectNav-v2 episodes、MTU3D、PTv3/Sonata、ZPlusM、MVSplat 和 FastSAM 等公开或受许可资源不重复上传。

## 失败披露

- 同 GPU 的 V187 baseline R10：旧 chain/video audit 通过，但从历史 232 步成功漂移成 284 步失败；因此旧审计不再作为充分条件。
- V189 PTv3-zero R16：链路和视频通过，但第 90 步后分叉，121 步结束而历史为 230 步；保存在 `evidence/`，不计入确认。

这些失败用于限定复现结论，没有被删除、重命名为成功或用于调参。
