# 三个案例可视化复现说明

阅读入口：`MATCH_VISUAL_DIAGNOSIS_ZH.md`。最终图片位于 `identity_visual_r3`；此前 r1、r2 图和所有实验评分均保留。

## 运行方式

在新机原实验包 `runtime/publication/bare_active_osg_e1p1_20261011_r1` 中运行：

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
../../physbench_envs/envs/physbench-objectnav-mtu3d/bin/python render_identity_cases_r3.py
```

程序要求新输出目录不存在，防止覆盖。再次运行须使用另一个新输出目录。r3 引用 r2、r1，三份代码需要一起保留；r3 只修正负号字体和标题布局，r2 增加实际点的 RGB 投影与沙发局部放大，r1 负责原始记录及语义网格解析。

## 输入

- 原 `identity_match_r1/per_episode.json`：定位点、原匹配结果及原点计数。
- 原 `e1p1/runs/*/understanding/active_decisions.jsonl` 与其指向的点簇、已观察 RGB/深度/位姿记录。
- 上一理解包 `bare_understanding_iou_e1p1_20261009_r1` 的冻结 `gt_glb_v3.py` 和 `gt_boxes_glb_v3`。
- 新机已安装的官方 HM3D 完整语义场景网格与实例说明。

原始点、网格、数据和权重留在远程，不下载本地。

## 核验

图像和实际点源文件按保存的校验值检查；从完整语义网格提取的真实物体包围范围与冻结框逐一一致。不优化配准、不用局部观测框替换完整物体、不用框内点代替实际选中点。

每场景 `evidence.json` 保存完整原评分和来源校验值；`projection_diagnostic.json` 记录各组总点数及 RGB 中可见的点数。二维投影过滤仅影响显示，不影响成绩。原 r1 与 r2 的点源、RGB、语义网格校验值和原评分已逐场景核对相同。

本次没有新的训练、仿真或评分任务；不需 GPU。真实表面用网格顶点展示，最近顶点距离是辅助排查，不等价于精确三角形表面距离。
