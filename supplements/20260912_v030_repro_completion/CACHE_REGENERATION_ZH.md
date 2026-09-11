# 用本项目数据与公开资源生成缓存

## 1. 先区分三个任务

|目的|必要输入|是否需要大缓存|
|---|---|---|
|核验论文已报告数值|已发布逐回合记录、selection、分析代码|不需要；主要表格和图4已独立重算通过|
|用已发布 v182 权重重新导航|公开场景/episodes/基础模型，本项目权重、冻结代码和配置|baseline/correct/raw/coordinate/zero 不需历史训练缓存；wrong-scene 需要先生成供体库|
|重新训练 v182|公开依赖，本项目采集策略权重、600回合选择、采集/标签/训练代码|需要重新生成 v177 特征缓存；不是用 v49 供体库替代|

“不分发缓存”不等于“没有依赖”。缓存可再生，但重建、行为策略、候选提取、相机与随机状态共同决定它，不能仅把 HM3D 场景送入一个任意 PTv3。

## 2. 本项目提供什么

本增补 HF `cache_regeneration.tar.gz` 包含：

- v49 的固定 `train_selection30.json`（文件名沿用历史，实际为600回合、145个 official-train 场景）；
- 原始供体索引6,640行、供体报告、合并报告；
- 15分片完整原始采集 records、teacher labels、provenance；用于核验行为/身份/标签时序，不把 teacher 输入部署策略；
- 历史 launcher 需要的 v25 参数文件，以及 v177 采集行为策略 `best_adapter_v172.pt` 和报告；后者虽然文件名是 v172，采集协议名是 `frozen_v175_bounded_source_policy`；
- v177 原两步链路烟测报告，仅作历史前置证据，不冒充新的环境验收。

本项目的 ZPlusM 六通道权重、v132 共享任务头、v182 三种子 source/final 权重已经在 HF。此前补充包的 `section_iv_e_navigation_training` 包含 v177 r2 原始记录、标签、质量字段审计、划分与训练报告，**不包含5,877个特征缓存**。训练缓存与 v49 的6,640个供体缓存不是同一个集合。

## 3. 公开资源与固定依赖

在研究服务器获取，不经过本机。必须自行拥有 HM3D 数据许可。

|资源|上游/本仓库定位|固定检查|
|---|---|---|
|HM3D/HM3D-Semantics、navmesh、ObjectNav-v2 train episodes|Habitat 官方数据；按已发布selection解析场景|不是换一套随机 episode；训练只能 official train|
|MTU3D源码|`https://github.com/MTU3D/MTU3D`|`c10335ce8effd881e481a5f669add7d040aec947`；发布的任务集成改动使用代码快照|
|MTU3D Stage1|上游 checkpoint|SHA256 `8d064237059b673eb0d93594fcc9d1f927afa4e8bd4fbb9ec0199c87bef42de0`|
|MTU3D OVON Stage2|不是任意Stage2或VLNCE头|`cf3dd7762e3078407eea4a544cbac9d3df09b2bc60c8770b0eee320df2a03254`|
|Sonata/PTv3|`https://github.com/facebookresearch/sonata`，代码`18c09ff8d713494f78a8213792262b910977a65d`|权重`c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50`；不能替换为任意PTv3训练权重|
|MVSplat|`https://github.com/donydchen/mvsplat`，代码`01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01`|re10k.ckpt：`83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`|
|STream3R|`https://github.com/NIRVANALAN/STream3R`|`7bdca8cf7ec206ff8b08c0941ad8286d72087d4f`；必须保留Nav3R已发布重投影和流状态集成，不能以原版代替Nav3R代码|
|FastSAM-x.pt|本仓库历史源码/上游权重说明|`752cadc2828edb1cd4bc4f9eb587100631af06ea2108f4c9ed56df4755701e76`|
|本项目六通道ZPlusM|HF `nav3r/model_mvsplat_prior_zplusm.safetensors`|`68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1`|

上述来源和版本取自已发布 `releases/historical_repro_20260831/snapshot/THIRD_PARTY.md` 与原始 provenance。遵循各自许可，特别是 Sonata/STream3R 的使用限制。本说明不是第三方许可证的重新授权。模型下载后用 `sha256sum` 校验。

## 4. 搭建独立运行树

示例均在 Linux 研究服务器执行。先按增补 README 下载自有数据；`SUP` 为本目录，`ASSETS` 为增补恢复根目录。不要在原实验目录执行采集，不要覆盖现有cache。

```bash
REPO=/path/to/Nav3R
SUP="$REPO/supplements/20260912_v030_repro_completion"
WORK=/data/physbench_nav3r_cache_regeneration
python "$SUP/tools/prepare_cache_workspace.py" --repository "$REPO" --workspace "$WORK"
```

此命令只复制已发布代码，并把 shell launcher 中原主机根路径字面替换为新根路径。回执列出前后SHA，**没有启动实验，也没有自动安装依赖**。它使用已发布恢复版代码，并未声称这些字节等于2026-08-17所有原始v49采集代码。

安装环境后将以下运行时路径指向取得的资源（可使用 symlink；应确认目标权限和SHA）：

```text
WORK/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
WORK/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
WORK/runtime/physbench_envs/hf_home/                 # 离线CLIP等依赖
WORK/runtime/physbench_envs/torch_home/
WORK/runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/
WORK/runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d/
WORK/runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin
WORK/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin
WORK/runtime/ptv3/checkpoints/sonata.pth
WORK/runtime/ptv3/sonata/                           # Sonata源码
WORK/runtime/fastsam/checkpoints/FastSAM-x.pt
WORK/runtime/zplusm/checkpoints/model.safetensors
WORK/runtime/mvsplat/checkpoints/re10k.ckpt
WORK/runtime/mvsplat/configs/costvolume_re10k.yaml
WORK/code/stream3r/                                # 固定上游源码
WORK/code/mvsplat/                                 # 固定上游源码
WORK/code/third_party/FastSAM/                      # 集成要求的FastSAM源码
```

MTU3D集成源码随 `code/third_party/MTU3D` 复制。完整依赖版本记录在旧包 `components` 和 `provenance` 的环境freeze/identity文件；不应仅安装最新版包来假设数值一致。需要先按原环境搭建并做小样本预检；本次未交付容器，也未验证空白机器自动安装。

把 `ASSETS/runtime/` 中本项目权重/报告合并到新 `WORK/runtime/`（只复制缺失文件，同名须SHA一致）。把既有HF `v182_offline/task_adapter_v132/` 映射到 `WORK/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/`。不要把模型放Git或提交token。

## 5. 生成 v49 类型的错误场景供体库

```bash
CAP="$WORK/runtime/objectnav_hm3d_v2/regenerated_v49_train600"
mkdir "$CAP"
cp "$ASSETS/cache_regeneration/v49/train_selection30.json" "$CAP/train_selection30.json"
export OBJECTNAV_V43_EXP_ROOT="$CAP"
export OBJECTNAV_V43_EPISODE_COUNT=600
export OBJECTNAV_V43_REJECTION_STATE_POLICY=reset_before_rotation_after_rejection
# 先单个训练回合；500步上限保持不变。不要把验证集成功率用来筛供体。
bash "$WORK/code/scripts/run_online_candidate_collector_v43_h100.sh" run 5 0 smoke0 500
```

**此处还不是独立验收通过的完整再生成结果。** 在已有主机上曾发现同GPU渲染/worker边界问题；采集前应将driver/worker放到不同物理GPU，按已发布 recovery split-device补丁/当前评估launcher检查EGL帧更新。如果采集器不能正确采用设备拆分，停止并报告，不把陈旧RGB生成的缓存当成有效输入。不要为了让命令跑通移除数据/冻结/质量检查。

检查单例 `provenance` 应为 baseline rollout、`adapter_used=false`、`shared_task_adapter_used=false`、target-free reconstruction、上述模型SHA一致。随后在**新的正式CAP**复制同一selection，用固定15片连续区间`0–39,40–79,…,560–599`完成全部600条；GPU4–7可队列并发，不复用单例输出凑数。每片例：

```bash
bash "$WORK/code/scripts/run_online_candidate_collector_v43_h100.sh" run 5 0-39 0 500
# 后续各片改变GPU、indices、shard；不要改传感器/扫描/步数等实验参数。
```

原始协议：600条、145场景、目标六类各100；360×640 RGB-D、HFOV42°、12次30°无目标扫描、2帧重建窗口、8视图观测、最大500动作、前进0.25m、转向30°；teacher在已决定动作之后计算，**不控制rollout**。这是供体采集协议，不是论文部署24次扫描协议。

完成后运行原后处理，再检查全库：

```bash
OBJECTNAV_V43_CAPTURE_ROOT="$CAP" OBJECTNAV_V43_SHARD_COUNT=15 \
OBJECTNAV_V43_EXPECTED_PER_SHARD=40 OBJECTNAV_V43_EXPECTED_TOTAL=600 \
bash "$WORK/code/scripts/postprocess_objectnav_candidate_v43_h100.sh"
"$WORK/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python" \
  "$SUP/tools/audit_regenerated_bank.py" --bank "$CAP/wrong_scene_bank_safe.jsonl" \
  --output "$CAP/regenerated_bank_contract.json"
```

`prepare_wrong_scene_bank_v30.py` 只保留scene/category/decision/候选覆盖率等允许字段，删除teacher/outcome；必须使用其**新输出索引**，不要把旧6640行索引直接指向数量不同的新缓存。部署加载器先验证全库存在，再根据与当前case不同的训练场景进行固定排序，三复本取不同供体；不能只挑历史成功使用的供体。

历史索引只作比对。重新采集的决策数/局部张量可能与6640不同，应记录新index SHA、原始记录及采集版本；固定此新库对所有wrong-scene组共用。这样的实验称“同协议重新采集供体的重复实验”，**不能声称精确复现历史图4的所有轨迹和数值**。历史图4数值核验仍用已发布原始记录，不需要新库。

## 6. 再生成 v177 训练缓存并训练 v182

先把固定600条selection置于原launcher要求的运行树路径：
`WORK/runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json`。
本增补提供v177的行为策略权重/报告；既有补充数据提供r2的记录/标签/质量审计。使用：

```bash
export OBJECTNAV_V177_CAPTURE_ROOT="$WORK/runtime/objectnav_hm3d_v2/v177_regenerated_quality_fields_train600"
bash "$WORK/code/scripts/run_objectnav_v177_bounded_source_capture_600_h100.sh"
```

**先审阅脚本调度并执行其对应单例烟测，不要在资源不足时照搬24进程。** 原脚本24片、GPU4–7每卡6进程；排队执行相同分片不改变数据/超参。保持bounded-source行为策略、no-teacher rollout、`local_confidence/local_observation_count/local_age`字段。按脚本完成merge、cache audit、v178 quality contract/preflight；任一失败停止，不能跳过。

将新CAP映射为两阶段训练脚本要求的
`WORK/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822`。
不要用旧labels指向新但不对应的cache；使用本轮新labels保持episode/decision identity一致。接着对42/123/777分别：

```bash
export OBJECTNAV_V182_SEED=123 OBJECTNAV_V182_GPU=5
export OBJECTNAV_V182_OUTPUT="$WORK/runtime/ptv3/retrained_v182_source_seed123"
bash "$WORK/code/scripts/launch_objectnav_v182_layer34_source_formal_h100.sh"
export OBJECTNAV_V182_SOURCE="$OBJECTNAV_V182_OUTPUT"
export OBJECTNAV_V182_OUTPUT="$WORK/runtime/ptv3/retrained_v182_gate_seed123"
bash "$WORK/code/scripts/launch_objectnav_v182_layer34_gate_formal_h100.sh"
```

固定Phase-A 3000步、Phase-B1500步，116/29 train-scene划分、每场景最多96决策、每250步选择。三种子按原aggregate脚本验收。不要把新训练checkpoint冒充论文部署的固定seed123权重，论文推理仍用SHA `39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b`。

## 7. 成本和验证边界

历史 v49 缓存约136GiB，v177约117GiB；生成需要保留RGB-D/重建、候选、语义与MTU3D前向计算，不能只按PTv3推理速度估算。先用单例测实际耗时与峰值显存，再推算600条，保留缓存和临时文件至少数百GB磁盘；本增补没有启动全量再采集/训练，因此不提供未经测量的固定完成时间。

本说明补齐“自己的数据+公开依赖→再生成”的协议和命令入口；**不会把仅有说明写成从头重训验收通过**。数据缺失、环境错误、缓存身份不一致必须如实失败。仅原始记录复算、逐文件SHA验证、输入契约检查通过，也不等于干净环境闭环或原训练逐位重现。
