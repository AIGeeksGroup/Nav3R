# 五通道 Binary-hint baseline：按历史配置重训与复核

日期：2026-09-12。所有大数据、初始化模型和新训练权重仅存新远程机；本目录保存代码、历史配置和小型核验结果。当前不是新的融合消融或调参实验，也不是 MTU3D 导航 baseline。

**已完成：100 步重训、HM3D 6 场景和外部 27 序列完整评测。论文六项汇总误差与旧值的最大相对差异为 0.14576%。** 详见 [完整报告](REPORT_ZH.md)。这是新权重的近似性能复现，不是找回旧训练后文件。本文保留原执行笔记；公开部署入口请以 [README](README.md) 为准。

## 1. 要恢复的模型

恢复对象是论文 v030 重建表中的 **Binary-hint precursor**：RGB 三通道，另加由 MVSplat 稀疏点投影得到的深度提示与二值有效掩码，共五通道。保留预训练 RGB tokenizer；深度与掩码经过独立 hint tokenizer 和归一化，通过 `tanh(hint_gate)` 残差加入 Stream3R。没有六通道版本的连续置信度通道或局部门控。

历史权重名为 `n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors`，历史 SHA256 为 `a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed`。该**训练后**文件仍未找到。本轮从已验证的历史五通道初始化权重重新训练；即使指标接近，也不能声称找回了同一个二进制权重。

## 2. 本次找回的原始数据

原始数据实际上已经存在于同名 Hugging Face **dataset 类型仓库**，不在 model 类型仓库的文件列表里。此前“完整原始数据缺失”的判断据此订正。

- 数据：`AIGeeksGroup/Nav3R`，`repo_type=dataset`，固定 revision `8e07bbe128e4be22c613f76c039c582bd6391890`，`data.tar.gz`。
- 压缩包：36,492,507,797 bytes；SHA256 `defd8a3b1f28c0eaee0d37412629a320d49be98cb61d64065e6252fb154874b6`，与 2026-07-21 报告完全一致。
- 全量结构核验：57 个 train 场景、6 个 test 场景，10,267 帧，10,330 个 NPZ（其中包含场景 metadata，不能全部称为相机文件）。所有引用的 RGB/depth/camera 文件存在且非空，所有相机矩阵形状和有限性正常；每场景首尾图像/深度尺寸和格式正常。
- 数据包也包含外部数据；本轮 HM3D 验证不需要重新采集轨迹。
- 访问仍需具备仓库及底层数据的合法访问权限，不能将“服务器能够下载”误写成“任何匿名用户都能下载”。

初始化权重：model 类型仓库同名，revision `ca730370406b5c94f009fc3a09c0c0a91453540a`，`nav3r/model_mvsplat_prior.safetensors`，SHA256 `112dd82a913d97201c130151513cf2a50bf82f43cde218b3a748c395aeaa471c`。MVSplat `re10k.ckpt` 的 SHA256 为 `83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`。

## 3. 训练协议与边界

直接读取历史实际运行保存的 `config.yaml`，SHA256 `fc952c0585b8509be858131af47d812af5d82c3ef57a984bb2f6f8fe886940bb`，而不是重新组合当前默认配置：

| 项目 | 固定设置 |
|---|---|
| 训练场景 | 原始 57 场景；历史配置没有 51 场景筛选 |
| 随机种子 | 42 |
| 训练步数 | 100；烟测仅 2 步，不纳入性能结论 |
| batch / accumulation / views | 1 / 1 / 8 |
| 可训练部分 | hint tokenizer、hint norm、标量 hint gate；主干冻结 |
| 优化器 | AdamW，目标 LR 1e-5，betas 0.9/0.95，weight decay 0.05 |
| gate 初始化 | 0.005 |
| MVSplat | 256×256，near/far=0.5/20，不启用自适应深度 |
| 几何提示 | 点权重阈值 0.2，半径离群分位数 0.99，最多 120000 点 |
| 提示 dropout | 0.1 |
| 精度 | bf16 mixed |
| 模型选择 | 单 epoch、100 steps 的历史训练 checkpoint；不根据本轮测试修改配置 |

历史调度器按 epoch 比例换算成 step 后，100 步全部处于 warmup 区间。本轮原样保留，不能把看似异常的调度器顺便改成另一套训练方法。

历史五通道阶段没有独立验证集，曾使用六个测试场景校准参数；后续六通道阶段才建立 51/6/6 划分。本次只复核历史已选定配置，不新增测试集调参，也不把历史先驱模型包装成从未使用过测试反馈的独立确认性实验。

环境为新机 H100、现存 reconstruction 环境及隔离依赖 overlay，历史硬件是 L40S。因此区分“协议复现”和“历史权重逐位恢复”。使用已发布 frozen code 的五通道兼容路径，保留代码 SHA；不能声称整个运行环境与 7 月旧机逐位相同。

## 4. 文件与执行顺序

1. `prepare_historical_assets.py`：远程下载固定 revision，严格 SHA 核验、安全解压。
2. `preflight_binary_environment.py`：创建独立 frozen code 副本，检查训练依赖。`training_overlay_requirements.txt` 不修改共享环境。
3. `audit_historical_data.py`：全量核验文件引用、相机矩阵和场景划分，在新工作目录建立数据软链接，避免改动原始解压树。
4. `run_historical_binary.py` / `launch_training.py`：读取保存的历史配置；仅改路径并加入只读审计回调。烟测通过后才允许 100 步正式训练。
5. `binary_repro_hooks.py`：核验初始化逐张量一致、五通道结构、非零有限梯度、逐步训练样本、主干冻结与可训练参数确有变化。
6. frozen code 中 `nav3r/export_fp32_safetensors.py`：导出新训练权重并执行严格加载检查。
7. `run_historical_eval.py`：沿用 `historical_eval_config.json` 的全部历史评测参数，逐项检查有效配置、六个场景顺序与每场景 8 视图。

`historical_metrics.json` 是旧结果，不是本轮新结果；新结果始终放在新命名目录，不覆盖旧记录。后续结论见本目录的最终复现报告及对应运行回执。

已完成的训练核验：`formal_r1` 共 100/100 步非零有限梯度，五个提示分支张量均改变，所有冻结网络张量保持逐位相同；包括初始化和写盘共 268.886 秒，fit 阶段 230.834 秒，显存峰值 15910.073 MiB。最终 gate 为 0.00527247833（历史为 0.00530361524）。该差异原样保留，未据此重训或调参。

新权重 `formal_r1/model.safetensors` 为 network-only FP32，大小 4,764,169,668 bytes，SHA256 `307619dd7b0f47d8426ddff01c9854f0da22e76e1845ca6ee83eb73c4738adf1`。它不含训练计数器，严格加载缺失/意外键均为 0。小补丁 `binary5_retrained_adapter.safetensors` 为 1,618,412 bytes，SHA256 `bd46aee5a5fe724b3061096f30617af9c674cb3f7d22af9cce5e992bbe2f70ff`；`restore_adapter_weight.py` 已独立重建出 SHA 完全相同的完整新权重。

首轮烟测停在新增审计回调中，原因是原初始化文件除 1408 个网络张量外，还含 `epoch_fraction`、`train_total_images`、`train_total_samples` 三个计数器。修正仅允许这三个非网络键后，第二轮两步烟测通过。冻结源代码、训练配方和最终模型选择逻辑没有为此修改。

## 5. 评测口径

论文对应 HM3D 六场景：`kf_every=1` 后等间隔选最多 8 视图，`geometry_camera_policy=input_both`，使用给定相机参数；不是无位姿纯 RGB-SLAM 测试。深度与参考几何用于监督/评测，不应混淆为目标位置驱动导航。

主要比较 Raw Accuracy、Raw Completeness、Metric Accuracy、Metric Completeness。Raw 单位是评测器尺度归一化单位；Metric 单位为米，均越低越好。ICP 后指标单列辅助诊断，不拿来替代论文的 Raw/Metric 指标。

历史 HM3D 均值分别为 0.64847449、1.03447044、0.50288067、1.06820000。预先固定报告所有六个场景和等权均值的差值，不挑场景、不按结果改步数、损失或 checkpoint。

外部评测使用原 `nav3r_external_blind_v1.json`（SHA256 `7dec5cad207be8a42220f461e782b7fae8b5756cad7c4883488b6b12628d3046`）：18 条 SevenScenes 测试序列和 9 条 NeuralRGBD 序列。完整执行固定 27 条，汇总按序列等权，不能把两套数据集的均值直接各占 50%。`run_historical_external_eval.py` 不覆盖原 manifest，保持原序列及选帧规则；仅把相对数据根路径解析到新机解压目录。

## 6. 新机执行位置

根目录：`/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/physbench_binary5_reproduction_20260912`。

环境解释器为 `runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python`。这里的 `runtime` 指上述项目的 runtime 根目录。本地已有的同 SHA 冻结源码位于 `publication/v030_repro_gapfix_20260912_worktree/supplements/20260911_v030_cpl/components/reconstruction_frozen_release`；新机使用其独立副本 `frozen_code`。环境导入来源及文件 SHA 见 `receipts/` 中的 manifest，不需要把已存在源码重新下载一遍。

下面命令应在新机本目录中执行，`$PY` 指该环境解释器；已有输出受到防覆盖保护。不要原地重复执行已完成阶段。

```bash
# 已完成的两步架构烟测、100步正式训练
"$PY" launch_training.py --stage smoke --output-name smoke_r2 --gpu 7
"$PY" launch_training.py --stage formal --output-name formal_r1 --gpu 7

# 导出 network-only 权重和小补丁
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  "$PY" export_retrained_binary.py --training-output formal_r1

# 固定的 HM3D / 外部评测分别在 GPU7 / GPU6 运行
"$PY" launch_evaluations.py

# 两套评测结束之后，以全部逐序列数据比较旧结果
"$PY" compare_reproduction.py
```
