# E1/E2 修复后真实 ObjectNav 烟测报告

## 1. 结论

E1（关闭 v183 active-class arbiter）和 E2（改为 `every_observation` 提交）均已在真实 HM3D ObjectNav 环境完成 2 个 episode 的动态烟测，并通过身份、权重、单变量、导航链路和视频审计。烟测只证明实现与运行契约正确，不作为方法有效性证据；两项各 66 条的正式实验已按预注册协议启动。

## 2. 为什么需要修复运行方式

早先的 `e1_no_v183_smoke_r1` 与 `e2_every_observation_smoke_r1` 都在第一条记录写出前退出，错误为“首次导航决策前不存在通过质量门控的点云缓存”。它们没有产生可用于比较的实验指标，原目录和日志均保留。

V182/V187/V189/V191 恢复审计随后确认：在当前机器上，同一物理 GPU 同时承载 Habitat EGL 渲染和 CUDA 模型 worker 会导致运行时边界问题。修复后的 smoke 使用已真实复现历史 v187 的代码：

- authentic v187 runner SHA256：`17ad9d19...e288`；
- split-device launcher SHA256：`4b64c090...0b48`；
- 原 worker SHA256：`9a5ee91d...4e79`，未修改；
- 模型、权重、selection、阈值、损失、预算和消融定义均未改变；
- 每项中模型 worker 与 Habitat renderer 使用不同物理 GPU。

该运行时修订在 smoke 结果产生前登记于 `configs/preregistration_e1_e2_recovered_runtime_amendment_20260831.json`。

## 3. E1：关闭 v183 arbiter

- 规模：selection index 0、1，共 2 个 episode；
- GPU：worker GPU6，renderer GPU7；
- 唯一方法变化：`OBJECTNAV_V183_ACTIVE_CLASS_SAFE=0`，不传 v183 mechanism report；
- v182 adapter SHA、shared task adapter SHA、V152 same-state audit、ZPlusM schedule 和所有导航参数保持不变；
- integrity status：`passed`，5/5 gates 通过；
- 18 次导航决策全部有有效点分支，其中点分支改变 argmax 8 次；
- v183 audit 出现次数严格为 0；
- ZPlusM 接受 197/220 次，接受率 89.55%；
- 2 条视频分别为 179、226 帧，帧数与动作数完全一致，非空且不冻结；
- smoke 上 StopSR@0.25 为 50%，与同两条 immutable v187 correct 相同；SR@0.10 为 0% 而 control 为 50%。样本只有 2 条，这个方向不用于调整协议或提前下性能结论。

## 4. E2：每观测提交地图

- 规模：同一 selection index 0、1，共 2 个 episode；
- GPU：worker GPU5，renderer GPU4；
- 唯一方法变化：`OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=every_observation`；
- v183 保持启用，26/26 次决策均含 v183 审计；
- integrity status：`passed`，5/5 gates 通过；
- 584 次 update request 全部对应 map commit，其中 245 次是纯转向后的 commit，证明该对照真实改变了提交机制；
- ZPlusM 有效尝试 571 次、接受 530 次，接受率 92.82%；
- 2 条视频分别为 254、356 帧，视频审计全部通过；
- smoke 的 SR@0.10、StopSR@0.25、SPL 和最终 DTG 与同两条 immutable v187 correct 逐项相同。它只能说明这两个 episode 上增加提交频率没有改变最终轨迹指标，不能外推到 66 条正式面板。

E2 轨迹全部写出后，本地 SSH 监督连接在后处理阶段断开；远程两条记录、视频和 chain audit 均已完整保存。之后只重新运行了确定性视频、ZPlusM 汇总和分析脚本，没有重跑或替换任何导航轨迹。

## 5. 正式实验

E1/E2 各 66 条正式轨迹已并行启动，共 132 条。GPU4/5/6 承担 8 个模型 worker，GPU7 只承担 Habitat 渲染，保持物理角色隔离。结果无论方向如何都会报告；不根据 smoke 或正式结果修改阈值、样本、停止规则或单变量定义。

## 6. 本地可复核文件

- `results/e1_no_v183_smoke_recovered_runtime_r1/analysis.json`
- `results/e1_no_v183_smoke_recovered_runtime_r1/treatment_chain_audit.json`
- `results/e1_no_v183_smoke_recovered_runtime_r1/treatment_video_audit.json`
- `results/e2_every_observation_smoke_recovered_runtime_r1/analysis.json`
- `results/e2_every_observation_smoke_recovered_runtime_r1/treatment_chain_audit.json`
- `results/e2_every_observation_smoke_recovered_runtime_r1/treatment_video_audit.json`

原始 JSONL 和 MP4 保留在远程实验目录，不复制到本机。
