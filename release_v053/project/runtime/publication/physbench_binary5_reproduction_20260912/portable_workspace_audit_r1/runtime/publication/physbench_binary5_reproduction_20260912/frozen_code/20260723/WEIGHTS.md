# 权重获取说明

GitHub 目录不保存大体积模型权重。

## 当前最佳重建权重

- Hugging Face 仓库：`AIGeeksGroup/Nav3R`
- 远端文件：`nav3r/model_mvsplat_prior_zplusm.safetensors`
- 本地对应文件：`model/model.safetensors`
- SHA-256：
  `68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1`
- 模型配置：`model/model_config.json`

加载时必须使用 `model/model_config.json` 中的六通道、连续置信度和局部提示融合
设置。该权重不能按仓库原版的五通道配置直接加载。

## MVSplat 依赖权重

`dependencies/mvsplat/re10k.ckpt` 同样不提交到 GitHub。本目录保留
`dependencies/mvsplat/costvolume_re10k.yaml`，用于记录其编码器配置。

