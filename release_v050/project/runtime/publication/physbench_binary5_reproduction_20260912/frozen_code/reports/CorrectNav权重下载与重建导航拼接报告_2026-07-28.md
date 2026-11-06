# CorrectNav 权重下载与 Nav3R 重建—导航拼接报告

日期：2026-07-28

## 1. 本次交付结论

CorrectNav 官方分享权重已经完整下载到远程 L40S，未在本机保存模型文件。权重、外部 SigLIP 视觉编码器、CorrectNav 代码均已完成结构和哈希校验。

重建到导航已不再只是“生成一个给导航用的 NPZ”：

1. MVSplat 产生稀疏几何先验；
2. zplusm 产生稠密点图、相机和连续置信度；
3. CorrectNav 读取 RGB 历史与语言指令，实际生成导航动作；
4. zplusm 对 CorrectNav 的第一个动作做置信度与前方净空审核；
5. 每轮只批准一个动作，执行后必须重新观察、重建和规划。

真实端到端冒烟测试已通过。远程 Demo 服务已更新并恢复在 `127.0.0.1:7860`。

## 2. 权重位置与校验

### 2.1 CorrectNav checkpoint

- 来源：北京大学 AnyShare 公开分享 `correctnav-ckpt`
- 分享地址：`https://disk.pku.edu.cn/link/AAFD453AC93DEE4A5F8C84C14CC73D0AC1`
- 远程只读原始目录：`/root/userdata/Nav3R/CorrectNav/weights/correctnav-checkpoint-1400`
- 部署目录：`/root/userdata/Nav3R/CorrectNav/deploy/correctnav-checkpoint-1400-localvision`
- 文件数：18
- 总大小：16,072,623,674 字节，约 14.97 GiB
- 主权重：4 个 `model-0000x-of-00004.safetensors` 分片
- 张量数：765
- 参数量：8,030,348,832
- 参数精度：全部 BF16
- 索引校验：缺失张量 0，额外张量 0

原始 checkpoint 没有被修改。部署目录用符号链接引用原权重，只复制并修改 `config.json`，把视觉编码器名称解析为远程本地路径。

### 2.2 SigLIP 视觉编码器

- 模型：`google/siglip-so400m-patch14-384`
- 远程目录：`/root/userdata/Nav3R/CorrectNav/hf_models/google/siglip-so400m-patch14-384`
- 主文件大小：3,511,950,624 字节
- SHA-256：`ea2abad2b7f8a9c1aa5e49a244d5d57ffa71c56f720c94bc5d240ef4d6e1d94a`
- 校验结果：与 Hugging Face LFS 公布哈希一致

## 3. 为什么这样拼接

CorrectNav 原生输入不是点云，而是：

- 一段 RGB 观察历史；
- 一条自然语言导航指令。

它输出 `Move forward / Turn left / Turn right / Stop`。因此不能把 zplusm 点云直接塞进 CorrectNav；这样既不符合它的训练方式，也会造成输入分布错位。

本次采用“语义规划 + 几何安全门”的组合：

```text
RGB 历史 ──────────────→ CorrectNav ─→ 候选动作
   │                                      │
   └→ MVSplat → zplusm → 点图与置信度 ────┤
                                          ↓
                                   第一个动作几何审核
                                          ↓
                                   本轮批准动作
```

两部分分工如下：

- CorrectNav 回答“根据指令应该往哪里走”；
- zplusm 回答“当前前方是否有足够可信、足够远的可行空间”。

## 4. 几何审核的具体规则

审核使用最后一帧对应的 zplusm 点图，并转换到当前相机坐标系；OpenCV 相机坐标中的 `+z` 为正前方。

当前实现：

- 检查画面中央 40% 宽度；
- 检查高度方向 25%～75%，排除容易被地面干扰的最下方区域；
- 置信度门槛取当前有效点置信度的第 50 百分位；
- 前方距离取可信深度的第 10 百分位，偏保守；
- 前进一步是 0.25 m，额外安全余量 0.20 m；
- 因此前进至少需要 0.45 m 可信净空；
- 如果可信点太少或净空不足，`MOVE_FORWARD` 会被改成 `STOP`；
- 原地转向和停止不做前进净空拦截。

CorrectNav 一次会建议多个动作，但只执行第一个审核后的动作。剩余动作记录为建议，不会连续盲走。真实机器人或 Habitat 执行一步后，需要取得新画面并重新运行闭环。

## 5. 真实端到端验证

输入是仓库 `examples/static_room` 的 4 张真实示例图，指令为：

> Walk forward through the room and stop before the obstacle.

### 5.1 重建结果

- MVSplat 图像对：3
- zplusm 提示覆盖率：0.22988485
- 原始点数：812,224
- 50% 置信度过滤后导出点数：406,112
- zplusm 权重缺失键：0
- zplusm 权重额外键：0

### 5.2 CorrectNav 结果

模型原始输出：

```text
Final Answer: Turn right,Turn right,Move forward,Turn right,Move forward,Move forward
```

按仓库原评测逻辑取前 4 个动作：

```text
TURN_RIGHT → TURN_RIGHT → MOVE_FORWARD → TURN_RIGHT
```

几何审核：

- 可信像素：35,357 / 40,768
- 可信比例：0.8673
- 前方保守近距离：0.6664 m
- 中位距离：0.8311 m
- 本轮原始第一动作：`TURN_RIGHT`
- 本轮批准动作：`TURN_RIGHT`
- 结论：真实 CorrectNav 模型已执行，且第一动作通过 zplusm 几何接口审核

性能：

- CorrectNav 加载：9.78 秒
- CorrectNav 推理：1.98 秒
- 输入：4 帧，`4 × 3 × 384 × 384`
- 推理精度：BF16
- 注意力实现：SDPA

这里的动作仅用于验证接口贯通。`static_room` 不是带有真实目标和轨迹标注的 R2R-CE 导航样本，所以不能把这一次动作当作正式 SR/SPL 成绩。

## 6. 代码与证据文件

主要实现：

- `nav3r/integration/correctnav_bridge.py`：输入打包、动作解析、几何净空审核
- `scripts/run_correctnav_navigation.py`：加载官方 CorrectNav 权重并实际推理
- `scripts/prepare_correctnav_smoke_scene.py`：生成真实 zplusm 冒烟测试场景
- `nav3r/visualization/app.py`：重建阶段生成 CorrectNav 输入包
- `nav3r/visualization/zplusm_app.py`：Demo 中调用 CorrectNav 并显示审核动作
- `CorrectNav/CorrectNav/conversation.py`：禁止无关模板在离线部署时尝试访问 Hub

本地保存的小型验证证据：

- `reports/correctnav_e2e_validation_20260728.json`
- `reports/correctnav_e2e_reconstruction_summary_20260728.json`
- `reports/correctnav_e2e_scene_manifest_20260728.json`

远程完整运行目录：

`/root/userdata/Nav3R/nav3r/visualization/runs/nav3r_20260728_141456_205854`

## 7. 已知边界与下一步

当前已经完成“重建结果参与导航决策”的真实拼接，但还不是完整导航系统：

1. 目前验证到“重建 → 模型规划 → 第一个动作审核”，尚未接入真实机器人底盘或 Habitat 的连续 `env.step`；
2. 几何门只审核当前朝向的前进一步，转向后必须重新观察；
3. Demo 相机位姿由模型估计，与正式 Raw Acc / Raw Completeness 的 `input_both` 口径不同；
4. 尚未在 R2R-CE `val_unseen` 上统计 SR、SPL、导航误差和 OS。

建议下一阶段按顺序完成：

1. 接 Habitat 单步执行循环；
2. 每步记录 CorrectNav 原动作、几何覆盖、审核动作和实际执行结果；
3. 先做小规模 20～50 条轨迹功能验证；
4. 再在 `val_unseen` 统一评测 SR、SPL、NE、OS；
5. 对比“纯 CorrectNav”和“CorrectNav + zplusm 几何门”，重点统计碰撞/错误前进减少量，以及是否损害 SR/SPL。
