# 冻结模型推理及训练的定位指南

优先按 `REPRODUCE.md` 核验原始结果。本页解释真正重跑所需的依赖和启动器，不声称本次重新完成了GPU推理。HF全量上传当前因容量阻塞；权重缺口见 `ASSETS_AND_LIMITS.md`。

## 1. 运行环境与路径

权威源码在 `components/cpl_remote/code`；实际启动器为 `components/cpl_remote/scripts/run_cpl_condition_shard.sh`，下层为 `code/scripts/run_objectnav_v26_eval_h100.sh`。历史绝对根路径为：

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
```

这不是开箱即用的便携容器。新机器应在独立运行副本中映射该根路径，或仅修改路径并记录diff，不能改写本包的冻结源码或旧结果。必须准备：

- `runtime/physbench_envs/envs/physbench-objectnav-habitat39`：Habitat驱动Python3.9。
- `runtime/physbench_envs/envs/physbench-objectnav-mtu3d`：MTU3D工作进程Python3.10。
- `runtime/staging/objectnav_v187_v189_v191_cpl_20260901`：对应本包 `components/cpl_remote`。
- `runtime/habitat/data/scene_datasets/hm3d`：合法获取的HM3D val场景；`runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2`：官方episode数据。
- MTU3D stage1、stage2-fine-tune-ovon、Sonata、FastSAM和文本encoder：按下层启动器给出的路径配置。第三方源码README/requirements在冻结源码和恢复包中，完整历史环境及依赖清单见恢复包 `smoke_reproduction`。
- `OBJECTNAV_V26_ZPLUSM_SOURCE` 必须指向包含 `stream3r/models` 的实际源码根；随包 `components/cpl_local/external` 是依赖快照，不要误以为 `cpl_remote/code` 自动包含全部Stream3R依赖。
- 六通道ZPlusM、v182 seed123和共享v132权重：核对 `ASSETS_AND_LIMITS.md` 的SHA；恢复其训练报告、aggregate、v183机制证据，路径逐项见上层启动器。不要将 task adapter 当作点云融合权重。

## 2. 固定协议

传感器360×640、水平FOV42°，初始无目标信息扫描 **12次×30°**，最多500步，前进0.25m，导航转角30°，原simulation视频6fps。历史恢复README中“24步扫描”的文字不适用于当前CPL启动器；以本节及实际命令为准。

必须保留 `defer_commit_until_translation` 地图提交语义、v183同状态仲裁、相同task head与所有权重、点云控制映射和selection。不要为匹配结果修改阈值。原驱动成功距离参数0.10m不代表表IV采用这个口径；论文STOP@0.25由显式STOP和最终DTG重新统计。

CPL合法条件为 baseline、correct、coordinate、raw_rgbd、ptv3_zero、semantic_zero、semantic_shuffle、wrong_scene_1/2/3。wrong-scene还需原安全wrong-scene bank（official train），不能临时改成验证场景。

## 3. 单个分片入口

恢复好独立运行树后，上层命令结构为：

```bash
bash scripts/run_cpl_condition_shard.sh \
  /absolute/selection.json /absolute/NEW_OUTPUT baseline 4 5 0
bash scripts/run_cpl_condition_shard.sh \
  /absolute/selection.json /absolute/NEW_OUTPUT correct 6 7 0
```

最后一个参数是selection内零基索引列表，而不是episode原始ID。先核验selection身份和原预注册，不要随意换场景。启动器使用worker/render分卡，GPU4–7是原调度约束，不是训练超参。资源允许可并行独立分片，但不得改变batch、种子或模型行为。输出必须是新目录。

断点续跑使用 `run_cpl_condition_resume.sh`：跳过已完成且可验收的episode，未完成episode从头重跑；不是中途模型状态恢复。所有失败日志保留，不能挑选有利结局。汇总以显式source manifest为准，不按目录glob混入失败尝试。

## 4. 离线训练和历史小样本复现

`components/diagnostics/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle` 是此前恢复验证包，包含 `smoke_reproduction` 的脚本、报告、input SHA和历史验收记录。v182离线小样本入口是其中 `scripts/run_v182_small_reproduction_h100.sh`。正式三种子的训练配置/命令与结果在旧HF `v182_offline` 和本包来源证据中；本次不会把未经重新训练验证的路径映射描述成端到端训练复现通过。

新补充的 `section_iv_e_navigation_training` 组保存v177 on-policy official-train缓存与source/gate训练材料；它是论文导航适配的数据，不是63场景的重建训练原始集。离线训练通过不等于在线重跑通过，两个验收需分别报告。

本次提交的验收：现有新机CPU重算表II/III/IV、图4、E1/E2通过；尚未进行一台干净机器上完整依赖安装、全模型推理和全部训练的再次验收。
