# 发布包验证记录

验证日期：2026-07-29

## 本地公开包检查

```text
python scripts/verify_github_release.py
OK  no credentials, model weights, or oversized files detected
```

检查范围包括：

- 私钥和常见凭据格式；
- Hugging Face token；
- 嵌入式密码；
- `.safetensors/.ckpt/.pth/.pt/.onnx`；
- 单文件超过 25 MiB；
- 已知本地远程控制辅助文件。

## 单元测试

执行：

```bash
python -m pytest -q \
  nav3r/tests/test_correctnav_bridge.py \
  nav3r/tests/test_r2r_closed_loop.py \
  nav3r/tests/test_navigation_proxy.py \
  nav3r/tests/test_official_threeway_20260723.py
```

结果：

```text
21 passed
```

其中重建—CorrectNav 桥与三策略闭环核心测试为 16/16 通过。

## 重建成果校验

执行：

```bash
python 20260723/scripts/verify_package.py
```

结果：

- 所有随 GitHub 包分发的成果、证据、配置和复现源码哈希通过；
- zplusm `model.safetensors` 显示 `EXTERNAL`；
- MVSplat `re10k.ckpt` 显示 `EXTERNAL`；
- 两项外部权重缺失属于预期行为。

## L40S 真实模型测试

远程结果保存在 `reports/integration_20260729/`：

- `reconstruction_correctnav_smoke.json`
  - zplusm/MVSplat 重建完成；
  - CorrectNav 生成有效动作；
  - 几何安全门完成审核；
- `habitat_render_smoke.json`
  - Habitat-Sim 0.3.3 EGL 渲染成功；
  - 30° 转向后两帧不同；
  - 明确标记 `formal_r2r_result: false`；
- `l40s_completion_state.json`
  - 环境、权重校验和已完成测试的机器可读状态。

## 尚未验证

以下测试不在本次发布结果内：

- R2R-CE v1-3 `val_unseen` 前 20 条三策略比较；
- 完整 `val_unseen` 三策略比较；
- 正式 SR/SPL/NE/OS/碰撞指标。

原因是测试机尚未获得授权 MP3D 场景和 R2R-CE episode 数据。任何非 MP3D
场景上的渲染或冒烟结果都不应被表述为正式 R2R-CE 成绩。

