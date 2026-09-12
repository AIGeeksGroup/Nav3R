# 五通道 Binary-hint baseline：重训复现补充（2026-09-12）

本目录对应论文 v030 **重建质量表中的五通道 Binary-hint precursor**，不是 MTU3D 导航 baseline，也不修改 v182/v187/v189/v191 权重。它补充此前缺失的五通道训练后模型的可执行替代复现路线。

**结论：按历史配方重训一次，完成 6 个 HM3D 场景及 27 条外部序列评测；论文六项汇总误差与历史值的最大相对差异为 0.14576%。这是新权重的近似性能复现，不是找回旧权重，也不是预注册等效检验通过。**

## 1. 从这里开始

- [完整中文报告](REPORT_ZH.md)：架构、历史演变、训练审计、全部 33 条序列和限制。
- [历史执行笔记](HISTORICAL_RUN_NOTES_ZH.md)：原新机上的实际执行位置与顺序；路径保留为取证记录，不是他人必须使用的绝对路径。
- [新旧逐序列比较](runner/reproduction_comparison.json)：全部配对数据与等权汇总。
- [适配器还原清单](adapter_manifest.json)：初始化固定 revision、五个改变张量、文件 SHA256。
- [实际环境与代码清单](observed_code_environment.json)：实际导入版本及源码 SHA，不是声称 183 个包都需要安装的 requirements。
- [HF 小型数据与权重目录（固定版本）](https://huggingface.co/AIGeeksGroup/Nav3R/tree/be8ab46b0104e067771c82d7953024372522f6e5/experiments/nav3r_binary5_retrained_baseline_20260912)：7 个文件、2,033,264 bytes，包含增量权重、日志、配置、逐序列结果和完整核验回执。[发布回执](publication_receipt.json) 确认既有 2,641 个文件未修改或删除。

## 2. 新旧结果与权重身份

| 指标（误差，越低越好） | 历史论文值 | 本次重训 | 相对差异 |
|---|---:|---:|---:|
| HM3D6 Raw Acc | 0.64847449 | 0.64810999 | −0.05621% |
| HM3D6 Raw Comp | 1.03447044 | 1.03482149 | +0.03394% |
| HM3D6 Metric Acc | 0.50288067 | 0.50214767 | −0.14576% |
| HM3D6 Metric Comp | 1.06820000 | 1.06816338 | −0.00343% |
| External27 Raw Acc | 0.48306758 | 0.48341698 | +0.07233% |
| External27 Raw Comp | 0.52152552 | 0.52174984 | +0.04301% |

Raw 是评测器归一化尺度，Metric 为米。External27 是 18 条 SevenScenes 与 9 条 NeuralRGBD **逐序列等权**，不是两个数据集各占一半。辅助 ICP 指标也完整保留，其差异更大；不能把上述范围扩大为“所有指标误差均不到 0.15%”。

- 历史训练后权重 SHA：`a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed`，**仍未找回**。
- 本次新模型 SHA：`307619dd7b0f47d8426ddff01c9854f0da22e76e1845ca6ee83eb73c4738adf1`，4,764,169,668 bytes，1408 个 `net.*` 张量。
- 本次增量权重 SHA：`bd46aee5a5fe724b3061096f30617af9c674cb3f7d22af9cce5e992bbe2f70ff`，1,618,412 bytes。

使用已存在初始化 + 五张量 patch 可**无损还原本次新模型**，并非近似量化压缩。不重新上传 4.76 GB 完整主干，也不替换论文历史值。

## 3. 只核验结果和还原已训练模型（不必重新训练）

以下命令在有权限的 **Linux 研究服务器**运行。桌面无需下载数据或权重。Python 需有 `huggingface_hub`、`torch`、`safetensors==0.8.0`；使用正常 `hf auth login` 授权，不把 token 写进命令或脚本。

```bash
cd /path/to/Nav3R/supplements/20260912_binary5_retrained_baseline
REV=be8ab46b0104e067771c82d7953024372522f6e5
python download_published_artifacts.py --revision "$REV" \
  --output /scratch/binary5_download --with-initializer
python verify_published_metrics.py --evidence /scratch/binary5_download/evidence

PKG=/scratch/binary5_download/experiments/nav3r_binary5_retrained_baseline_20260912
python runner/restore_adapter_weight.py \
  --initializer /scratch/binary5_download/initializer/nav3r/model_mvsplat_prior.safetensors \
  --adapter "$PKG/binary5_retrained_adapter.safetensors" \
  --manifest "$PKG/adapter_manifest.json" \
  --output /scratch/binary5_download/restored_model.safetensors
```

输出文件 SHA 必须等于上面的 `307619dd...`。核验工具会检查下载文件 SHA、解压路径安全及所有 33 对序列和四个分组的八项汇总指标。**这验证发布包及统计还原，不等于重新执行网络推理**；本轮已完成的网络推理证据保存在 HF 归档中。

上述发布后核验已在新机实际通过：[下载与完整还原回执](verification/post_download_verification.json)、[原始输出](verification/post_download_verification.log)。也可在一个尚未还原模型的新下载目录中，一次运行 `python verify_restored_release.py --download-root /scratch/binary5_download`，它将生成 `restored_from_hub.safetensors` 并复算全部指标。

## 4. 重新执行网络评测／历史训练

### 4.1 原始资产与源码

完整处理后数据实际已经存在于 [同名 dataset 仓库的固定版本](https://huggingface.co/datasets/AIGeeksGroup/Nav3R/tree/8e07bbe128e4be22c613f76c039c582bd6391890)，文件 `data.tar.gz`（36,492,507,797 bytes）。这订正此前只检查同名 **model** 仓库而认为原始数据缺失的结论。两种仓库不能混淆。合法数据许可与仓库访问权限仍是前提，不能保证匿名可下载。

初始化来自 model 仓库固定 revision `ca730370406b5c94f009fc3a09c0c0a91453540a` 的 `nav3r/model_mvsplat_prior.safetensors`。下载与 SHA 检查已写入 `runner/prepare_historical_assets.py`；数据与初始化都无需再上传。

MVSplat `re10k.ckpt` 是公开上游依赖，按 [已发布权重来源说明](../20260911_v030_cpl/components/reconstruction_frozen_release/WEIGHTS.md#2-mvsplat-re10kckpt) 获取，并核验 SHA `83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`。

网络／数据加载器／训练器／评测器均复用 [冻结源码](../20260911_v030_cpl/components/reconstruction_frozen_release)，已存在于 main 提交 `a562ba6b328c0462ad01b5b3974188d0f0df4729`，本次不复制或改动其实现。请使用本 PR 对应提交或包含它的 main。`prepare_reproduction_workspace.py` 会核对计算相关源文件与实际运行 SHA 一致；如果 Windows Git 自动换行导致不一致，请在 Linux checkout 或使用 `git -c core.autocrlf=false clone`，不要禁用 SHA 检查。

### 4.2 环境与目录

本轮环境为 Linux / Python 3.10.19 / PyTorch 2.5.0 / torchvision 0.20.0 / Lightning 2.5.0 / NumPy 1.26.4 / safetensors 0.8.0。基础依赖见冻结源码 requirements；实际版本以本目录环境清单为准。不要盲目升级已验证环境。

训练额外使用 `lightning-bolts==0.7.0`、`pytorch-lightning==1.9.5`（仅 bolts 兼容依赖，实际训练是 Lightning 2.5.0）、`roma==1.5.4`、`accelerate==0.34.2`、`h5py==3.11.0`；固定列表见 `runner/training_overlay_requirements.txt`。推理依赖还包括 `scikit-video==1.1.11`、`wandb==0.17.0`、`open3d==0.17.0` 等。已有环境使用隔离 overlay，不修改共享环境；全新环境可直接安装相应依赖。`preflight_binary_environment.py` 和 `preflight_evaluators.py` 必须先通过，不能忽略导入错误直接训练。

```bash
# 在已有兼容环境中；指定一个尚不存在的工作目录，至少150GB空闲空间。
python prepare_reproduction_workspace.py \
  --workspace /scratch/physbench_binary5_repro \
  --repo /path/to/Nav3R \
  --mvsplat-checkpoint /path/to/re10k.ckpt
# 如已有隔离overlay，可以另加 --inference-overlay /path/... --training-overlay /path/...

cd /scratch/physbench_binary5_repro/runtime/publication/physbench_binary5_reproduction_20260912
python prepare_historical_assets.py
CUDA_VISIBLE_DEVICES= python preflight_binary_environment.py \
  --output-name environment_preflight_r3.json --training-overlay "$PWD/training_dependency_overlay_r1"
python audit_historical_data.py
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python preflight_evaluators.py
```

为了忠实保留运行脚本的相对路径约定，准备器会在任意指定根目录内建立 `runtime/publication/...` 布局；无需拥有作者的 `/mnt/einsia/...` 路径。发布脚本与实际运行唯一的便携性改动是 `prepare_historical_assets.py` 的 BASE 改为脚本所在目录，**没有修改数据、模型、损失或训练参数**。未经改动的实际脚本原件也保留在 HF 证据压缩包中。

### 4.3 只重评已发布模型

完成前述数据/环境预检后，将第 3 节还原的模型路径作为 `--weights`。两个进程可分别用 GPU7/6，H100 上原本约 6 分钟／8 分钟；共享服务器、首次加载和硬件变化会影响时间。

```bash
python run_historical_eval.py --weights /scratch/binary5_download/restored_model.safetensors \
  --output-name hm3d_eval_r1 --gpu 7
python run_historical_external_eval.py --weights /scratch/binary5_download/restored_model.safetensors \
  --output-name external_eval_r1 --gpu 6
```

每个输出中的 `evaluation_receipt.json` 必须通过配置与序列审计。评估 HM3D6 采用历史 `kf_every=1`、最多8视图、`geometry_camera_policy=input_both`；不是旧探索记录的 `kf_every=100`，也不是无位姿 SLAM。不要复制历史 results 到新运行输出目录冒充重评结果。

### 4.4 从初始化重训

```bash
# 同一工作目录，前述预检通过之后。前台执行可直接看到完成状态。
python run_historical_binary.py --stage smoke --output-name smoke_r2 --gpu 7
python run_historical_binary.py --stage formal --output-name formal_r1 --gpu 7
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python export_retrained_binary.py --training-output formal_r1
python launch_evaluations.py  # 独立后台任务：GPU7 HM3D6、GPU6 External27
# 等两份evaluation_receipt.json均通过后再执行：
python compare_reproduction.py
python audit_training_trace.py
```

本轮烟测约1.5分钟，正式100步含初始化/写盘约4.5分钟，峰值约15.5GiB；不是给其他机器的性能保证。保持 seed42、100steps、batch1、accumulation1、8views 和历史全部参数不变。所有100步都在 warmup 区间，这是保存的历史协议，不是发布时“顺便修正”的设置。正式任务不会使用本轮测试指标选择或调整 checkpoint。

**新的再次训练可能得到另一个 SHA 和略不同指标。** 它应导出自己的 manifest；只有“下载本次已训练 patch 并还原”才要求得到本次 `307619dd...` SHA。不要把重新训练的权重硬改名为旧 `a815...`。

## 5. 复现边界与历史记录保护

五通道历史配置有57个候选训练场景，本轮100批实际抽到43个、800个视图；与6个测试场景无交集。后续六通道模型才采用51/6/6划分，不能将该划分倒套到五通道历史配方。历史五通道研发曾利用六场景测试反馈选配置，本轮没有新增调参，但不能消除这项历史限制。

本目录只增加五通道重建 baseline 的复现与核验材料，不覆盖旧目录、结果、权重、SHA 或论文；不声称所有论文实验由本次发布自动完成独立重跑。本补充包没有视频需求，也没有改变导航视频生成逻辑。

## 6. 本次发布核验范围

- GitHub：新目录、新分支，提交 [PR #9](https://github.com/AIGeeksGroup/Nav3R/pull/9) 到 main；不自动合并。
- Hugging Face：从固定发布版本重新下载补充包和既有初始化，逐文件 SHA 检查通过；完整模型无损还原 SHA 与本轮已评测模型完全相同。
- 统计：33 对序列、四种分组、八项指标从原始逐序列记录复算完全一致。
- 部署：换新路径准备工作目录时验证了 848 个计算源码文件 SHA；九项 CPU 导入预检通过，见 [工作目录回执](verification/workspace_preparation.json) 和 [环境预检](verification/environment_preflight_r3.json)。复用同机兼容环境/overlay，**没有声称已在全新空白容器里重新训练**。
- 保护：GitHub 仅新增本目录；HF 只新增上述 7 个文件；模型/数据未下载到桌面，GitHub/HF 仓库访问权限未改动。协作者需有仓库访问授权及相应数据许可。
