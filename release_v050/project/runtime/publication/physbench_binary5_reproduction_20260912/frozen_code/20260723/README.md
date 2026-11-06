# Nav3R 重建最佳成果（2026-07-23）

本文件夹只整理重建模块，不包含导航模块。

- `Nav3R_重建最佳成果报告_20260723.md`：中文详细报告与结果解释。
- `Nav3R_重建技术路线与统一评测报告_20260724.md`：面向项目介绍的技术路线、口径演进、训练过程与原版对比。
- `model/model.safetensors`：当前冻结的 Phase3am 最佳权重。
- `model/model_config.json`：加载权重时必须使用的通道、融合与评测配置。
- `dependencies/mvsplat/`：重建所需的 MVSplat re10k 权重与编码器配置。
- `WEIGHTS.md`：GitHub 不上传权重时的 Hugging Face 路径、哈希和加载说明。
- `reproducibility/`：核心实现、固化训练脚本、数据清单与测试的可复现快照。
- `evidence/`：统一官方测试、三种子验证、真实位姿扰动和外部盲测证据。
- `configs/`：官方测试场景清单及相关配置。
- `scripts/`：统一三模型评测、汇总与文件完整性校验脚本。
- `SHA256SUMS`：全部交付文件的 SHA-256。

权重很大，校验可能需要几分钟：

```bash
python scripts/verify_package.py
```

最终数值以 `evidence/official_threeway_comparison_20260723.json` 和中文报告为准。

GitHub 版本会排除 `model/*.safetensors` 和
`dependencies/mvsplat/*.ckpt`。当前最佳权重发布到 Hugging Face：
`AIGeeksGroup/Nav3R/nav3r/model_mvsplat_prior_zplusm.safetensors`。
