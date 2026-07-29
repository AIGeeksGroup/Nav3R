# Nav3R：zplusm 重建与 CorrectNav 导航拼接

本仓库整理了 Nav3R 当前已经完成的两部分工作：

1. **zplusm 重建优化**：MVSplat 生成稀疏深度、有效掩码与连续置信度，
   再由改造后的 STream3R 生成连续点云；
2. **重建—导航拼接**：CorrectNav 根据 RGB 历史和语言指令给出动作，
   zplusm 几何模块在动作执行前检查前方可信深度与安全距离。

仓库不包含任何模型权重、数据集、远程服务器凭据或实验缓存。权重来源与
放置位置见[权重说明](WEIGHTS.md)，本次发布的检查记录见
[验证记录](VALIDATION.md)。

## 当前状态

截至 2026-07-29：

- zplusm 最佳重建候选已冻结：Phase3am、seed 42、step 400；
- 训练方法已用 seed 42、123、777 复核；
- 统一六场景 HM3D 重建评测已经完成；
- 重建→CorrectNav→几何安全门的真实模型冒烟测试已经通过；
- 桥接与闭环单元测试 16/16 通过；
- Habitat-Sim 0.3.3 的 GPU/EGL 渲染和 30° 转向测试通过；
- `official4`、`single1`、`single1_zplusm` 三种导航策略已经实现；
- **尚未完成 MP3D + R2R-CE v1-3 `val_unseen` 正式闭环评测**，
  因此当前不能宣称 zplusm 已提升正式 SR/SPL。

L40S 上最新的拼接与渲染冒烟结果位于
`reports/integration_20260729/`。其中 Habitat 渲染结果明确标记
`formal_r2r_result: false`，不会被误当作正式导航指标。

换句话说，代码和主要接口已经拼接并通过非正式验收；最后仍需在授权
Matterport3D 场景中完成 20 条预检和完整 `val_unseen` 三策略比较。

## 重建结果

统一口径：六个 HM3D 场景、`input_both` 相机口径，数值越低越好。

| 模型 | Raw Accuracy ↓ | Raw Completeness ↓ |
|---|---:|---:|
| GitHub 初始版本 | 0.64848 | 1.03644 |
| Phase1 基线 | 0.64847 | 1.03447 |
| zplusm Phase3am | **0.62886** | **1.00312** |

zplusm 相对 GitHub 初始版本：

- Raw Accuracy 误差下降 **3.0264%**；
- Raw Completeness 误差下降 **3.2142%**。

六个场景中五个场景的两项核心指标同时改善；剩余一个场景约退化 8.95%。
完整证据保存在 `20260723/evidence/`，详细解释见：

- `20260723/Nav3R_重建最佳成果报告_20260723.md`
- `20260723/Nav3R_重建技术路线与统一评测报告_20260724.md`

## 方法流程

```text
连续 RGB 图像
    │
    ├─ MVSplat → 稀疏深度 + 有效掩码 + 连续置信度
    │
    └─ zplusm/STream3R → 点云、深度、相机与几何置信度
                            │
语言指令 + RGB 历史 ────────┼─ CorrectNav → 候选动作
                            │
                            └─ 几何安全门
                                  │
                     执行一个动作并重新观察
```

CorrectNav 一次可能生成多个动作，但本项目每轮只执行第一个通过审核的动作。
执行后重新获取图像、重建和决策，避免连续盲走。

## 目录结构

```text
nav3r/
  bridge/          MVSplat 到 STream3R 的重建桥
  eval/            重建评测
  integration/     CorrectNav/Nav-R1 数据接口
  navigation/      三策略闭环、CorrectNav 策略和几何门
  visualization/   zplusm Demo
  tests/           单元测试
scripts/
  run_phase3*.sh                     重建训练与选型脚本
  eval_correctnav_r2r_single_gpu.py   单卡 R2R-CE 评测
  run_correctnav_r2r_l40s.sh          三策略顺序运行
  smoke_reconstruction_correctnav_l40s.py
  smoke_habitat_render_l40s.py
configs/           训练、评测和固定数据划分
20260723/          无权重的最佳重建成果、证据和复现快照
mvsplat/           MVSplat 源码快照，不含权重
stream3r/          STream3R 源码快照，不含权重
reports/           阶段报告和机器可读结果
third_party/       第三方版本、获取脚本和必要补丁
```

## 第三方代码

发布包内保留了 MVSplat 和 STream3R 的源码快照及原许可证。CorrectNav 没有
直接复制进来；使用下面的脚本获取固定提交并应用离线 tokenizer 补丁：

```bash
bash scripts/fetch_third_party.sh
```

脚本还会获取 Habitat-Lab v0.3.1。版本和修改说明见
[`third_party/VERSIONS.md`](third_party/VERSIONS.md)。

## 环境

完整重建与导航推理需要 Linux、CUDA GPU 和较大的模型权重。已验证环境：

- NVIDIA L40S 48 GB，单卡；
- Python 3.9；
- PyTorch 2.1.2 + CUDA 12.1；
- Habitat-Sim 0.3.3；
- Habitat-Lab 0.3.1；
- Transformers 4.40.0。

准备 L40S 推理环境：

```bash
bash scripts/fetch_third_party.sh
bash scripts/setup_habitat_l40s.sh
bash scripts/setup_correctnav_inference_l40s.sh
bash scripts/setup_zplusm_inference_l40s.sh
```

所有运行环境和缓存默认写入仓库的 `runtime/`，该目录已加入 `.gitignore`。

## 放置权重

下载后建议使用以下目录：

```text
20260723/model/model.safetensors
20260723/dependencies/mvsplat/re10k.ckpt
weights/correctnav-checkpoint-1400-localvision/
```

zplusm 必须配合：

```text
20260723/model/model_config.json
```

它是六通道模型，不能按仓库初始五通道配置加载。具体下载来源、SHA256 和
CorrectNav 的 SigLIP 配置见 [`WEIGHTS.md`](WEIGHTS.md)。

## 快速验证

不加载大模型的接口测试：

```bash
pytest -q \
  nav3r/tests/test_correctnav_bridge.py \
  nav3r/tests/test_r2r_closed_loop.py
```

验证重建成果包（权重缺失时显示 `EXTERNAL`，不算失败）：

```bash
python 20260723/scripts/verify_package.py
```

检查公开发布目录是否误带权重、凭据或超大文件：

```bash
python scripts/verify_github_release.py
```

`SHA256SUMS` 记录发布目录中全部文件的校验值；Linux 上可运行：

```bash
sha256sum -c SHA256SUMS
```

真实模型冒烟测试：

```bash
python scripts/smoke_reconstruction_correctnav_l40s.py \
  --image examples/static_room/00.png \
  --image examples/static_room/01.png \
  --instruction "Walk forward through the room toward the far wall, then stop." \
  --zplusm-weights 20260723/model/model.safetensors \
  --mvsplat-checkpoint 20260723/dependencies/mvsplat/re10k.ckpt \
  --mvsplat-config 20260723/dependencies/mvsplat/costvolume_re10k.yaml \
  --correctnav-root CorrectNav/source \
  --correctnav-model weights/correctnav-checkpoint-1400-localvision \
  --output-json experiments/reconstruction_correctnav_smoke/result.json
```

## 正式导航评测

正式口径固定为：

- R2R-CE v1-3 `val_unseen`；
- 授权 MP3D 场景；
- 前进 0.25 m；
- 转向 30°；
- 成功距离 3 m；
- 最多 162 步；
- 同一 episode 顺序比较三种策略；
- 指标：SR、SPL、NE、OS、碰撞和耗时。

先运行 20 条：

```bash
MAX_EPISODES=20 bash scripts/run_correctnav_r2r_l40s.sh
```

预检无致命问题后运行完整 `val_unseen`：

```bash
MAX_EPISODES=0 bash scripts/run_correctnav_r2r_l40s.sh
```

R2R-CE episode 可以公开下载；MP3D 必须按官方许可申请。不得用 HM3D 或其他
GLB 替代后宣称为正式 R2R-CE 结果，也不要把 MP3D 上传到 GitHub。

## Demo

本机有 CUDA 环境时：

```bash
python demo_nav3r.py --local
```

远程运行时必须自行设置连接信息，仓库不含服务器地址和密钥：

```bash
export NAV3R_REMOTE_HOST="<your-host>"
export NAV3R_REMOTE_SSH_PORT="22"
export NAV3R_REMOTE_USER="<your-user>"
export NAV3R_REMOTE_REPO="/path/to/Nav3R"
export NAV3R_SSH_KEY="$HOME/.ssh/id_rsa"
python demo_nav3r.py --remote
```

## 限制

- 导航正式 `val_unseen` 指标尚未产生；
- 当前正式重建序列最多约 8 帧，长视频仍需系统验证；
- 局部置信度在较大位姿误差下仍可能失效；
- Demo 使用模型估计相机，与重建报告的 `input_both` 口径不能直接比较；
- 当前成果证明的是“总体平均改进”，不是每个场景都改进。
