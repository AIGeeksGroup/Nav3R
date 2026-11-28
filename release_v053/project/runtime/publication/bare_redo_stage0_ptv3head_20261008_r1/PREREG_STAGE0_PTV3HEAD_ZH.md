# Stage 0 预注册：身份头加入候选局部 PTv3 特征，是否在 MTU3D 自身 query 特征之外增加物体定位信息

包：`publication/bare_redo_stage0_ptv3head_20261008_r1/`（scope 标签 `stage0-head`）。
写于计算任何点云特征或任何带点云的训练结果之前。只用 TRAIN 数据（train600 + sup145），不读 val，也不在 val 上做任何选择。

## 1. 问题与对照

- 问题：在协议修复后的新数据上，候选局部点云（PTv3）信息能否在 MTU3D 自身 query 特征（qfeat）和 logit 之外，增加目标物体定位（grounding）信息？
- 处理臂 P：同一个身份头，输入为 `qfeat+logit+ptv3`。
- 对照臂 Q：已训练好的部署头 `runs_strict/s_q_mlp_s{42,123,777}`，输入为 `qfeat+logit`。来自 `bare_redo_head_20261007_r1`，本研究不重训。
- 两臂使用完全相同的行、标签、分区和训练器。唯一差别是 `--inputs` 中多了 `ptv3`。

## 2. 数据（全部只读）

- q 行：`bare_redo_head_20261007_r1/qrows/qrows_v2_1.pt`，sha `4f0affb2…`。共 6340 行，按 S2 场景分区：training 4498 / selection 919 / confirmation 923。
- 严格标签：`strict_labels/strict_positives.json`，sha `714473e8…`。严格物体行：training 2781 / selection 540 / confirmation 574。
- 训练器：`f3_head_fusion_train_v1c.py`，sha `41be8421…`。字节级拷贝到本包，逐字不改。

## 3. 点云特征定义（与原 F3 的 `ptv3` 输入相同）

原 F3 的定义来自 `f3_pack_decisions_v1.py`、部署端 `f3_head_infer.ptv3_pool` 和 `nav3r/integration/ptv3_candidate_local.py`：

1. 候选局部记忆 `bind_highres_ptv3_to_candidates`：对每个候选中心（agent 坐标系），取三层壳 (0–0.5 m, 32 点)、(0.5–1.5 m, 20 点)、(1.5–3 m, 12 点) 中最近的点及其 PTv3 高分辨率特征，共 64 个 token，每个 1088 维。
2. 池化：对 `mask & 距离 ≤ 1.5 m` 的点（≤ 52 个）的 backbone 特征取均值，存为 fp16。只算真实物体候选。没有这样的点时，特征为 0，`ptv3_valid=False`。
3. 头内部：`LayerNorm(Linear(1088→64))(ptv3) × ptv3_valid`，与训练器一致。

本研究在修复后的几何上重算这个特征：

- 地图：用 rollback-aware MapState（`bare_redo_p1_20261007_r1/p1v2_common.py`，sha `7776b4a0…`）按 inflow 回放 M0（部署 LRU，131072 点）。每个决策都要求回放 sha 等于采集记录的 `map_sha256`。
- 预处理：部署的 `DEPLOYED_PREP` 和 `DEPLOYED_ENV`，`prepare_sonata_from_sim3_aligned_navr1_package`，reference pose 取 inflow 的 `reference_pose_c2w_opengl`，normal_neighbors 16。
- 编码：部署的 `PTV3TokenEncoder` 构造（`ENCODER_KW`），调用 `encode_frozen_backbone`。
- 候选坐标：inflow 的 `query_locs_mtu3d`，用部署的 `transform_mtu3d_hm3d_locations_to_agent_frame` 变换到 agent 坐标系。`query_valid` 全为真；真实候选用 `real_obj_mask`。
- 主编码器：**冻结 Sonata**（`ptv3/checkpoints/sonata.pth`，sha `c5ced5ac…`），与原 F3 特征来源一致。
- 次编码器：redo S1 backbone（`runs/s1_ft_v2/best_backbone.pt`，sha `b3a40f6c…`）。S1 只在 training 场景上训练，checkpoint 按 selection 场景的点级 goal mIoU 选出，因此 confirmation 场景是干净的。次编码器只作次要报告。

### 特征有效性门槛（任一失败即停止并报告，不训练）

- G1：所有回放决策的 M0 sha 都与记录相等。
- G2：每个 q 行决策的 inflow 中，`query_locs_mtu3d`、`real_obj_mask`、`baseline_ground_logits` 与 q 行完全相等（最大绝对差 ≤ 1e-6）。
- G3：编码点数等于采集记录的 `highres_point_count` 的决策比例 ≥ 95%（其余描述）。
- G4：导出身份检查。新 pack 除 `ptv3` / `ptv3_valid` 外的所有字段，与部署头的 `trainer_inputs/packed/pack_00.pt` 逐字段完全相同。
- G5：评估身份检查。本包评估脚本对 Q 臂三个 run 和 P 臂所有 run，复现训练器 `result.json` 中 selection / confirmation 的 pick-correct 和逐决策选择，必须完全一致。

## 4. 训练（与部署头相同，只改 inputs）

- 参数：`--inputs qfeat+logit+ptv3 --hidden 256 --epochs 40 --lr 1e-3 --wd 1e-3`，严格标签用 `--positives-json`。
- seed：42 / 123 / 777。
- 中位种子规则：`sorted([(selection pick_correct_new, run 名)])[1]`，与 `median_seed_v2.py` 相同。训练器内部的 checkpoint 选择（selection pick-correct 最高，并列取训练损失更低）不变。
- 对照 Q 的中位种子已定为 s777（selection 0.880）。

## 5. 打乱对照（检验头是否真的用了点云特征）

- 打乱方式：在每个分区内部，把所有真实候选的（池化特征, valid）对做一次随机置换，跨行打乱，seed 20261008。这样候选与特征的对应关系被破坏，但特征的边缘分布不变。
- SH-T：训练打乱对照。用 P 臂中位种子，在打乱后的特征上训练，并在打乱后的 selection / confirmation 上评估。
- SH-E：测试时打乱。P 臂中位种子头不重训，直接在打乱后的 confirmation 特征上评估。
- 次编码器做同样的 SH-T / SH-E，只描述。

## 6. 指标（selection 与 confirmation 都报告；判定只用 confirmation）

- M1，主指标：严格 pick-correct 率，与训练器 `result.json` 的定义相同。只在严格物体行上计算：真实候选中 fused logit 的 argmax 是否为严格正例。
- M2：fused logit 的 AUROC。在分区内所有行的所有真实候选上合并计算，正例为严格正例。
- M3：规则 D。
  - θ 用与 `dec_override_calibration_v2.py` 相同的预注册规则，在**该头自己的 selection** 上选：网格为 selection 决策最大 fused logit 的 (50,60,70,75,80,85,90,95) 百分位；要求精度 ≥ 90% 且无目标行误触发 ≤ 3%（整数精确判定）；取严格行覆盖最大者；并列取 θ 最低。
  - confirmation 上报告该 θ 下的精度、覆盖和误触发率。
- 置信区间：confirmation 的 24 个场景做场景簇 bootstrap，10,000 次，seed 20261008，取百分位 95% CI。差值都是配对的（同行同标签）。

## 7. 判定规则（主编码器 Sonata）

主终点 Δ = P 中位种子的 confirmation M1 − Q 中位种子（s777）的 confirmation M1。

**"点云增加信息"成立**，需要同时满足：

- (a) Δ > 0，且 95% CI 下界 > 0；
- (b) 测试时打乱（SH-E）使 P 中位头的 confirmation M1 下降，配对差 CI 上界 < 0；
- (c) 训练打乱对照（SH-T）的 confirmation M1 低于 P 中位头（点估计）。

其他情况：

- 只满足 (a)、但 (b) 或 (c) 不成立 → "增益不能归因于点云信息"。
- Δ > 0 但 CI 含 0 → "未证明（正向趋势，不显著）"。
- Δ ≤ 0 → "无增益"。

支持性证据（不能单独使结论成立）：

- M2：ΔAUROC 的 CI > 0；
- M3：confirmation 上 P 头的规则 D 精度 ≥ 90%，且覆盖差的 CI 下界 > 0；
- 三种子均值之差（P 三种子 confirmation M1 均值 − Q 三种子均值）。

次编码器（S1 backbone）的结果按同样的统计报告，标为探索性。它不能推翻或挽救主判定；如果主判定为否而次编码器为正，只能写成"需新预注册确认"。

## 8. 不做的事

- 不调任何超参，不换结构，不做 family 网格。
- 不读 val，不用 confirmation 做任何选择。
- 不加类别相关规则。
- geom 输入仍为 NaN 占位，不使用。
- 不碰闭环。
- 结果如何都照实报告。

## 9. 存储

- 保留：候选池化特征（每个编码器约 1 GB fp16，只存真实候选）、run 目录、评估 json 和报告。
- 删除：重建便宜的 trainer_inputs pack（每份约 1.5 GB），删除前保留 sha。
