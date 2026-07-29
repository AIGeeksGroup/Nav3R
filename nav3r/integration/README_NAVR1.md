# Nav3R zplusm → Nav-R1 联合接口

## 当前实现

联合接口把 zplusm 的真实输出整理成 Nav-R1 论文和代码都需要的三类输入：

- 最多 8 张 RGB 历史帧，尺寸为 `224×224`；
- 最多 8192 个真实重建点，包含世界坐标、归一化坐标、颜色和 zplusm 置信度；
- 相机位姿、内参、语言导航指令和四种离散动作定义。

每次运行 zplusm Demo 后，会在对应的 `nav3r/visualization/runs/...` 目录生成：

- `navr1_scene_input.npz`：供 Nav-R1 推理读取的张量；
- `navr1_scene_manifest.json`：坐标系、形状、来源和版本说明；
- `navr1_navigation_plan.json`：沿已观测相机轨迹生成的离线动作契约验证。

## 必须区分的两件事

`navr1_navigation_plan.json` 是几何执行器的离线验证结果。它把相邻相机位置转换成
`MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP`，用于证明 zplusm 坐标与 Nav-R1
动作接口已经接通。

它不是 Nav-R1 语义策略的预测结果，因为公开 Nav-R1 仓库仍存在以下缺口：

- 评测代码用固定 token `[1,2,3,4,5]` 代替真实指令分词；
- 多个 3D 数据集加载器返回随机点云或随机图像；
- 缺少论文所述 Fast-in-Slow 双系统的完整部署入口；
- Hugging Face 只提供分卷的 `pytorch_model.bin`，没有标准模型配置和 tokenizer；
- 远程检查确认 checkpoint 有约 1.79 亿参数，前缀包括 `txt_encoder`、
  `unified_encoder`、`decision_head` 和 `frontier_embedding`，与 GitHub
  `NavR1Policy` 所需的 `backbone/policy_head/reasoning_head` 完全不匹配。

因此，正式推理需要补齐与 checkpoint 对应的模型类、配置和特征预处理代码。
当前代码不会用 `strict=False` 跳过主体权重，也不会把几何计划冒充 Nav-R1
的理解或导航结果。

## 下一层闭环

真正的在线闭环需要：

1. zplusm 持续更新点云、深度和当前相机位姿；
2. Nav-R1 慢系统根据历史帧、点云和指令更新语义记忆；
3. Nav-R1 快系统输出短期动作；
4. Habitat 或真实机器人执行动作并返回新 RGB-D；
5. 根据新观测重新重建、推理和避障。

当前场景包固定了第 1 步到第 2 步之间的数据契约，并为第 3、4 步保留相机和动作信息。
