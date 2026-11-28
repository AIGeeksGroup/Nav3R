# 公开发布包验证记录

生成日期：2026-08-07

## 已执行

- `python scripts/verify_public_release.py`：通过；
- `python -m compileall -q nav3r scripts`：通过；
- Git Bash `bash -n scripts/*.sh`：通过；
- 核心 CPU 测试：56 passed。

核心测试集合：

```text
nav3r/tests/test_ptv3_navr1_bridge.py
nav3r/tests/test_ptv3_training_aux_loss.py
nav3r/tests/test_ptv3_multiwindow_pipeline.py
nav3r/tests/test_zplusm_rgb_scale_gate.py
nav3r/tests/test_zplusm_pointcloud_geometry.py
nav3r/tests/test_zplusm_calibration.py
```

## 发布内容检查

- 未包含 `.pt/.pth/.ckpt/.safetensors/.bin`；
- 未包含 `.npy/.npz/.ply/.pcd/.glb`；
- 未包含数据归档、训练/测试样本、日志、runtime、缓存或 PID/lock；
- 未包含 SSH 私钥、服务器地址、账号或访问令牌；
- 无单文件超过 50 MiB；
- 第三方源码许可证保留；
- 远程实验路径在轻量 evidence 中替换为 `${NAV3R_ROOT}` 占位符。

## GPU 验证边界

GPU 结果不在本地重新运行；本包保留了远程正式实验的轻量 JSON、SHA 和因果审计。模型参数和数据未从远程下载。最终结果作用域为离线 OVON，不允许声称闭环 SR/SPL。

