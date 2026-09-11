# 模型权重来源

本 GitHub 版本不包含任何权重。请勿把下列文件直接提交到 Git。

## 1. zplusm 最佳重建权重

- Hugging Face 仓库：<https://huggingface.co/AIGeeksGroup/Nav3R>
- 文件：`nav3r/model_mvsplat_prior_zplusm.safetensors`
- 建议放置：`20260723/model/model.safetensors`
- SHA256：
  `68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1`
- 配置：`20260723/model/model_config.json`

该权重来自 Phase3x 配方 seed 42 完整 500-step 训练中的 step 400，并经过
三训练种子、真实位姿扰动和外部盲测门槛复核。模型输入为 RGB、稀疏深度、
有效掩码和连续置信度，共六通道。

## 2. MVSplat `re10k.ckpt`

- 上游仓库：<https://github.com/donydchen/mvsplat>
- 上游模型入口：
  <https://drive.google.com/drive/folders/14_E_5R6ojOWnLSrSVLVEMHnTiKsfddjU>
- 文件：`re10k.ckpt`
- 建议放置：`20260723/dependencies/mvsplat/re10k.ckpt`
- SHA256：
  `83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`
- 编码器配置：
  `20260723/dependencies/mvsplat/costvolume_re10k.yaml`

## 3. CorrectNav

- 代码：<https://github.com/owlet914/CorrectNav>
- 固定提交：`f719e7fd77dd115572b9829ff4d43956b9c75467`
- 官方权重下载：
  <https://disk.pku.edu.cn/link/AAFD453AC93DEE4A5F8C84C14CC73D0AC1>
- 建议部署目录：
  `weights/correctnav-checkpoint-1400-localvision/`

CorrectNav 配置引用视觉编码器：

- `google/siglip-so400m-patch14-384`
- <https://huggingface.co/google/siglip-so400m-patch14-384>

离线部署时，可以下载 SigLIP 到本地，并在 CorrectNav `config.json` 中把视觉
编码器路径改成本地目录。不要改动原始权重文件；建议复制配置或建立部署目录。

## 4. 可选的 Nav-R1

Nav-R1 不是当前正式拼接路线的导航模型，但仓库保留了兼容接口：

- 代码：<https://github.com/AIGeeksGroup/Nav-R1>
- 权重：<https://huggingface.co/AIGeeksGroup/Nav-R1>

当前正式路线使用 CorrectNav。

## 5. 数据不是权重

正式导航评测还需要：

- R2R-CE v1-3 `val_unseen` episode；
- 获得许可的 Matterport3D 90 场景。

MP3D 受学术许可约束，不能随本仓库分发。

