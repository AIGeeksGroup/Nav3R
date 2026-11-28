# 论文表述问题清单（v049，2026-11-05）

发布准备过程中发现。除特别说明外，证据都经我亲自核实。表 I、III–VI 的数字本身全部通过重算，这里只涉及表述。

**处理状态（2026-11-05）：** 第 1 处按作者决定保留，**这条局限仍然存在**。第 2–7 处已在论文 v050 修改，第 7 处已核实（训练配置 `nav3r_point_outlier_quantile=0.99`，过滤点到坐标中位数的距离）。详见 `paper/icra2027/versions/v050/README_ZH.md`。以下表格保留发现时的原始内容。

## 建议修改

| # | 位置 | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| 1 | IV-B Results："on held-out HM3D" | 对比的五通道基线调参时用过测试集反馈，"held-out" 不准确 | 我们公开的 binary5 README："Historical five-channel tuning used test feedback before an independent validation split was introduced" | 去掉 "held-out"，或写明这一局限。**这是审稿人可以直接查到的不一致，优先级最高** |
| 2 | Training："train for 500 steps" | 发布的权重是 500 步计划中第 400 步的检查点 | 冻结记录 `phase3x_ratio_preserved_global_seed42_n500_step400` | 改为 "a 500-step schedule, with the step-400 checkpoint selected on validation" |
| 3 | IV-B Protocol："adds continuous confidence and fine-tuning to its five-channel binary-hint parent" | 两者之间还有一个 Phase 2 阶段，论文没提 | `experiments/provenance/phase2_maskconf/config.yaml` 存在，学习率 1e-5；训练链见重建核对报告 | 补一句训练阶段说明，或放进补充材料 |
| 4 | Training：点分支 | 没写点头从 R2 头初始化（在冻结 Sonata 特征上训练）；0.462 就是这个初始化的起点 | `run_p1v2_chain_v2_1.sh`：`--head-init $R2HEAD` | 补 "initialized from a head trained on frozen Sonata features" |
| 5 | Ablation："(311--315 with visible goals)" | 这是 Nav3R−X 的配对数；表里 Act. 列的值来自 X−MTU3D，配对数是 309–314 | 重算：Nav3R−X 为 311–315，X−MTU3D 为 309–314 | 改为 "309--315" |

## 可选补充

| # | 位置 | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| 6 | Training："the retention policy is selected on training episodes" | 说法成立，但选择时用了身份头做 rule-D 代理，而身份头不属于 Nav3R | `PREREG_M5SELECT_FINAL_ZH.md` | 可放进补充材料 |
| 7 | 方法 III-C：稀疏视角先验 | 据审计，实现里有一个 0.99 离群分位数，论文没提（**我未核实**） | `mvsplat_bridge.py` | 核实后可在补充材料说明 |

## 表 II 的披露

五通道的**原始权重没有找到**（见 [recon_check/RECON_AUDIT_ZH.md](recon_check/RECON_AUDIT_ZH.md)），表 II 的 Binary 列目前无法用原权重重跑。存档结果与表 II 一致，重训版本差 0.146% 以内。这不是论文错误，但如果发布时承诺可复现，需要说明。

## 查过、没有问题的项

- **"605,185-parameter hint branch and camera/depth heads"**：审计认为这个参数量只算了提示分支。语法上数字修饰的就是提示分支，不算错；想更清楚可以改语序。
- **"Episodes without an insertion match MTU3D's success in every arm"**：重算 10 个组差异都是 0，成立。
- **"Re-running 360 episodes per system reproduced all 720 outcomes"**：成败 720/720 一致，成立。动作序列有 7 个回合不同，说的是结果一致，表述准确。
- **R2 初始化的数据泄漏**：R2 头只用 S2 训练场景，与点分支用同一划分，没有问题。
