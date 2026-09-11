# Nav3R v030 实验备份清单

核对日期：2026-09-11。范围：当前 v030 英文/中文稿，包括已替换的 refined 图3、STOP-aware 图4与983回合表格。

本次仅编制清单、检查本地指定路径和结果来源；没有执行数据复制、远程下载或新的实验。远程位置、规模和哈希来自已有运行配置及审计记录，本次没有登录远程重验。目录存在不代表依赖完整。

**备份目标应是“原始数据 → 冻结代码与权重 → 逐回合/逐序列结果 → 统计 → 论文图表”整条链路。仅保存 PDF、LaTeX ZIP、报告或 Hugging Face 链接不足以形成完整备份。**

## 一、按论文实验逐项勾选

| 完成 | 实验/论文位置 | 必须保留的内容 | 主要本地入口 |
|---|---|---|---|
| ☐ | 重建训练、选择；方法部分 | 3R-HM3D全部63场景的RGB、深度、内外参、帧顺序；实际51/6/6划分；采集/处理脚本；五通道及六通道训练配置、日志、权重、选择记录 | configs/data_splits；重建冻结报告；重建历史源码 |
| ☐ | HM3D重建定量；表II | 六个冻结测试场景；两模型各逐序列metrics与run_config；raw/metric评测器、共同摄像机约定和汇总程序 | experiments/recon_phase3_20260721/final_test |
| ☐ | 外部重建迁移；表II | 18个7-Scenes、9个NRGBD序列；RGB/深度/相机/轨迹；精确抽帧manifest；两模型逐序列结果与程序 | experiments/external_blind_phase3aq；configs/data_splits/nav3r_external_blind_v1.json |
| ☐ | 导航接口训练；方法部分 | 4,075训练决策、1,758选择决策及29个选择场景；teacher标签、split、采样索引、缓存；readout与gate两阶段权重、训练日志和选择记录 | 历史恢复包 evidence/v182_offline；remote_assets |
| ☐ | 320回合主对照；表III | baseline/correct/raw_rgbd三组，共960条正式轨迹；固定selection；动作与决策日志、STOP/DTG/路径长度、视频；E0的STOP重算和分场景/距离分箱分析 | reports/v191_v187_full386_20260824；补充实验 results/e0_stop_latency |
| ☐ | 983回合全量对照；表IV | 两组各983条，共1966条；全部身份、原始JSONL、视频、完整性与链路审计；STOP重算、bootstrap脚本和配对明细 | CPL reports/full983_r21_20260908 与 scripts |
| ☐ | 十条件机制对照；图4 | 66身份×10条件=660条原始轨迹及视频；坐标扰动种子、wrong-scene donor库及匹配索引；STOP重算、逐回合三复本均值和CI | CPL results/mechanism66_stop025_20260908 |
| ☐ | 提交质量与精确回退诊断；结果部分 | 39,107次重建proposal的接受/拒绝明细、误差、质量字段；661组Ground及661组Decision精确恢复的审计、输入和脚本 | 320 diagnostics；v030/audit；CPL审计 |
| ☐ | 去除仲裁 E1；接口诊断 | 正式66回合对照与处理组、原始动作/decision/guard日志、选择身份、单变量检查、统计脚本和CI | 补充实验 results/e1_no_v183_formal_disjoint_pairs_r1 |
| ☐ | 每帧提交 E2；接口诊断 | 正式clean r2的66回合、共享对照、map commit/rotation-only日志、65/66动作一致性证据及分叉审计 | 补充实验 results/e2_every_observation_formal_disjoint_pairs_r2 |
| ☐ | 历史运行时统计；讨论 | 原始时间字段、episode/decision日志、E0统计脚本、已有环境与设备信息 | results/e0_stop_latency；320原始运行目录 |
| ☐ | 图1–图3真实图示 | 原RGB、深度、相机、点云、逐步cache/admission状态、原动作回放、选scene/step/candidate记录；绘图程序与可编辑源文件 | teaser目录；figure_candidates；v030/figure_source |

注意：320主面板、36场景的66机制面板、14场景的E1/E2面板必须各自保留selection，不能仅凭“66”混用。36场景机制66已包含在983中；按identity×condition追踪复用关系，不把重复文件当独立样本。983正式比较只有baseline与correct，不应依据较早README把raw_rgbd写成已完成983组。

## 二、代码、权重与运行环境

- ☐ 同时备份历史正式代码快照、预注册SHA对应原件、实际运行补丁、CPL代码和启动脚本。当前根目录代码可能已继续开发，不能替代历史版本。
- ☐ 保留Nav3R/Stream3R、MVSplat、MTU3D、Sonata/PTv3及实际调用的图像/语义组件源码、版本、配置、第三方子模块内容与本地修改。
- ☐ 保留五通道Binary模型与六通道Confidence模型，不能只留效果更好的模型。正式评测配置中的目标位置见“本地路径表”；这两个权重目前都不在相应本地路径。
- ☐ 保留MTU3D Stage-1、Stage-2 OVON、Sonata/PTv3、FastSAM、MVSplat，以及v132共享任务适配器。
- ☐ 保留v182 seed123的readout源权重、部署gate权重、训练报告和选中的checkpoint步数。重训所需的初始化模型和teacher/采集策略依赖也要沿训练报告追溯；只留最终adapter足够推理，不足够重训。
- ☐ 保留重建训练checkpoint、优化器/学习率调度器/RNG状态（如果原训练有保存）、完整配置和日志；如果原来没存，记录缺失，不能由最终权重补称已可精确续训。
- ☐ 导出实际运行环境的conda/pip版本、Python/CUDA/cuDNN、Habitat-Sim版本、编译选项、GPU型号及驱动；可用时保存容器镜像或conda-pack，并保留启动命令与路径映射。
- ☐ 特别保留CPL的split-device配置、渲染调度修订和缺点云回退规则。这些是已经记录的运行条件。

已记录的重要SHA256（备份后用实际文件再校验）：

| 文件角色 | SHA256 |
|---|---|
| 六通道Nav3R/ZPlusM正式重建权重 | 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1 |
| v182 seed123部署adapter | 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b |
| v182 seed123 readout源checkpoint | 9a9dcf098d71701ba4baf543d29edd239ebe753f199735714906cded33f47baf |
| v132共享任务adapter | ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45 |
| MVSplat re10k | 83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a |

六通道重建seed42与导航adapter seed123是两个不同训练阶段的种子，不要混淆。

## 三、远程原始资产：优先取回

以下相对路径统一基于远程runtime根目录：

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
```

| 完成 | 相对路径或索引 | 应取回内容 |
|---|---|---|
| ☐ | objectnav_hm3d_v2/v191_cpl_full983_final_r21_20260908 | source_manifest、审计、逐视频journal、statistics_r22b、statistics_stop025、失败/恢复记录；其中symlink视图须连同真实源文件保存 |
| ☐ | objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901 | 983中的复用记录；机制baseline/correct/coordinate原始文件 |
| ☐ | objectnav_hm3d_v2/v191_cpl_interim216_val36_r1_20260902 | 983原始运行的一部分，baseline/correct JSONL和视频 |
| ☐ | objectnav_hm3d_v2/v191_cpl_remainder701_val36_r1_20260905 | 983原始运行的一部分，baseline/correct JSONL和视频 |
| ☐ | objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901 | 机制其余七条件、donor关联信息、日志、原视频 |
| ☐ | objectnav_hm3d_v2/v189_cpl_stop025_reanalysis_20260908 | 图4采用的新STOP分析及输入溯源 |
| ☐ | staging/objectnav_v187_v189_v191_cpl_20260901 | 远程实际运行代码、selections、配置、输入与冻结清单；本地CPL包未见selections顶层目录，需保留远程正式文件 |
| ☐ | objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824 | 320三组原始轨迹、视频、重建与决策诊断 |
| ☐ | objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823/correct | E1/E2共享的正式对照组 |
| ☐ | publication/icra2027_v011_new_experiments_20260831/results/e1_no_v183_formal_disjoint_pairs_r1 | 正式E1处理组及审计 |
| ☐ | publication/icra2027_v011_new_experiments_20260831/results/e2_every_observation_formal_disjoint_pairs_r2 | 正式E2处理组及审计，不能用不完整r1替换 |
| ☐ | objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822 | 训练原始缓存：历史清单125,390,599,091 bytes，约116.8 GiB，6,607文件；含5,877个.pt及600视频；另保留teacher/split/采样契约 |
| ☐ | ptv3/objectnav_v182_layer34_source_formal_r2_seed123_20260823 | 两阶段训练的source权重、配置、日志及报告 |
| ☐ | ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823 | 部署权重、gate训练、checkpoint选择过程 |
| ☐ | zplusm/checkpoints/model.safetensors | 六通道最终重建权重 |

五通道模型及完整重建训练数据：历史配置指向旧项目根目录下的experiments/train_mvsplat_20260721与data/processed_hm3d；旧机路径线索为/root/userdata/Nav3R。须按冻结报告/运行配置追踪实际文件，当前本机指定位置没有这些资产。不能把E4准备目录的1,063个文件子集当成3R-HM3D全部63场景。

原始场景与数据还要保留：HM3D与HM3D-Semantics的GLB、语义注释、navmesh，官方ObjectNav-v2 train/val episode及goal view_points、scene配置、类别映射；3R-HM3D采集结果；外部27序列。恢复包的公开发布未包含这些场景资源。

历史HF备份索引为AIGeeksGroup/Nav3R仓库的experiments/objectnav_v182_v187_v189_v191/，本地有2026-08-31验收记录；它包含历史320等资产，但不能由此推断新增CPL983也已发布。当前所读全量报告明确记录CPL发布及自包含验证尚待完成。本次未在线核验HF现状。

## 四、图表与统计需要特别保存的文件

- ☐ 320含STOP口径：E0的analyze_stop_latency_e0.py、e0_stop_latency_analysis.json及input_provenance所列原始JSONL。
- ☐ 983含STOP口径：CPL/scripts/analyze_cpl983_stop025.py、其依赖脚本及reports/full983_r21_20260908/statistics_stop025.json。
- ☐ 图4含STOP口径：CPL/scripts/analyze_cpl66_stop025.py、results/mechanism66_stop025_20260908/analysis_stop025.json及配对明细。保留旧端点结果作溯源，但重绘当前图4必须用新STOP文件。
- ☐ bootstrap随机种子、100,000次抽样、scene归属与回合权重；主面板/E1/E2的scene等权CI和CPL的episode加权CI分别保存。
- ☐ 图1原始视图、点云和真实生成脚本；整个teaser_stream3r_20260906目录含多个候选，按安装图件哈希识别最终版本。
- ☐ 图2的PDF/SVG及历史制作源、实拍/点云素材；已批准文件以v030/figures/reconstruction.*为准。
- ☐ 图3以v030/figure_source/navigation_refined和v030_fig3_refined_20260909为准。真实案例mL8ThkuaVTM、episode 0、map step42、decision step43、candidate24，RGB step35/42；保留原始回放归档，而不只是渲染PNG。该candidate是支持示意，不是执行动作。
- ☐ 图4绘图脚本v030/figure_source/draw_figures.py、results.facts.json、figures/mechanism_comparison.*、字体依赖和图层修订记录。

## 五、本地可直接复制的路径

以下为建议范围；存在项可整目录保存，再依据manifest去重。目录层面的范围是保守备份范围，不表示其中每个历史候选都进入论文。远程尚未下载的项也列出以暴露缺口。

| 组 | 内容 | 本地路径 | 检查 |
|---|---|---|---|
| 01 | 论文与当前图表 | [D:/Desktop/Nav3R/paper/icra2027/versions/v030](<D:/Desktop/Nav3R/paper/icra2027/versions/v030>) | 存在（未验证目录完整性） |
| 01 | 中文论文 | [D:/Desktop/Nav3R/paper/icra2027/versions/v030_zh_literal_review](<D:/Desktop/Nav3R/paper/icra2027/versions/v030_zh_literal_review>) | 存在（未验证目录完整性） |
| 01 | 双语源码包（不包含全部实验资产） | [D:/Desktop/Nav3R/paper/icra2027/versions/Nav3R_v030_bilingual_sources.zip](<D:/Desktop/Nav3R/paper/icra2027/versions/Nav3R_v030_bilingual_sources.zip>) | 存在（未验证目录完整性） |
| 02 | CPL代码、配置、报告、统计及审计 | [D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901](<D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901>) | 存在（未验证目录完整性） |
| 03 | 历史正式代码、训练证据、320及诊断复现 | [D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831](<D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831>) | 存在（未验证目录完整性） |
| 04 | 重建代码发布快照，按冻结SHA核对 | [D:/Desktop/Nav3R/github_release_20260729](<D:/Desktop/Nav3R/github_release_20260729>) | 存在（未验证目录完整性） |
| 04 | 当前重建与导航源码 | [D:/Desktop/Nav3R/nav3r](<D:/Desktop/Nav3R/nav3r>) | 存在（未验证目录完整性） |
| 04 | 当前Stream3R源码 | [D:/Desktop/Nav3R/stream3r](<D:/Desktop/Nav3R/stream3r>) | 存在（未验证目录完整性） |
| 04 | MVSplat源码与配置 | [D:/Desktop/Nav3R/mvsplat](<D:/Desktop/Nav3R/mvsplat>) | 存在（未验证目录完整性） |
| 04 | 评测实现 | [D:/Desktop/Nav3R/eval](<D:/Desktop/Nav3R/eval>) | 存在（未验证目录完整性） |
| 04 | 启动、采集、训练、分析脚本 | [D:/Desktop/Nav3R/scripts](<D:/Desktop/Nav3R/scripts>) | 存在（未验证目录完整性） |
| 04 | 第三方依赖及本地补丁 | [D:/Desktop/Nav3R/third_party](<D:/Desktop/Nav3R/third_party>) | 存在（未验证目录完整性） |
| 04 | 配置及数据划分 | [D:/Desktop/Nav3R/configs](<D:/Desktop/Nav3R/configs>) | 存在（未验证目录完整性） |
| 04 | 代码历史（另保留未提交修改） | [D:/Desktop/Nav3R/.git](<D:/Desktop/Nav3R/.git>) | 存在（未验证目录完整性） |
| 05 | HM3D正式评测及选择结果 | [D:/Desktop/Nav3R/experiments/recon_phase3_20260721](<D:/Desktop/Nav3R/experiments/recon_phase3_20260721>) | 存在（未验证目录完整性） |
| 05 | 外部27序列正式评测 | [D:/Desktop/Nav3R/experiments/external_blind_phase3aq](<D:/Desktop/Nav3R/experiments/external_blind_phase3aq>) | 存在（未验证目录完整性） |
| 05 | 重建冻结与测试/选择报告 | [D:/Desktop/Nav3R/reports/frozen_reconstruction_candidate_phase3am.json](<D:/Desktop/Nav3R/reports/frozen_reconstruction_candidate_phase3am.json>) | 存在（未验证目录完整性） |
| 05 | 重建最终测试汇总 | [D:/Desktop/Nav3R/reports/phase3_final_reconstruction_test.json](<D:/Desktop/Nav3R/reports/phase3_final_reconstruction_test.json>) | 存在（未验证目录完整性） |
| 05 | 外部评测汇总 | [D:/Desktop/Nav3R/reports/phase3aq_external_blind_reconstruction.json](<D:/Desktop/Nav3R/reports/phase3aq_external_blind_reconstruction.json>) | 存在（未验证目录完整性） |
| 05 | 历史代码哈希与冻结评测器 | [D:/Desktop/Nav3R/reports/provenance](<D:/Desktop/Nav3R/reports/provenance>) | 存在（未验证目录完整性） |
| 06 | 320主实验汇总和诊断 | [D:/Desktop/Nav3R/reports/v191_v187_full386_20260824](<D:/Desktop/Nav3R/reports/v191_v187_full386_20260824>) | 存在（未验证目录完整性） |
| 07 | 图1完整候选与源数据 | [D:/Desktop/Nav3R/paper/icra2027/teaser_stream3r_20260906](<D:/Desktop/Nav3R/paper/icra2027/teaser_stream3r_20260906>) | 存在（未验证目录完整性） |
| 07 | 图2历史源素材与制作过程 | [D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v025_reconstruction_original_structure_002](<D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v025_reconstruction_original_structure_002>) | 存在（未验证目录完整性） |
| 07 | 图2补充溯源素材 | [D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v025_reconstruction_faithful_001](<D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v025_reconstruction_faithful_001>) | 存在（未验证目录完整性） |
| 07 | 已批准的图3制作包 | [D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_refined_20260909](<D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_refined_20260909>) | 存在（未验证目录完整性） |
| 07 | 图3原始案例与筛选来源 | [D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_realcase_20260908](<D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_realcase_20260908>) | 存在（未验证目录完整性） |
| 07 | 图3密集场景筛选来源 | [D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_densecase_20260908](<D:/Desktop/Nav3R/paper/icra2027/figure_candidates/v030_fig3_densecase_20260908>) | 存在（未验证目录完整性） |
| 08 | 3R-HM3D处理数据，配置指向的路径 | [D:/Desktop/Nav3R/data/processed_hm3d](<D:/Desktop/Nav3R/data/processed_hm3d>) | 指定本地路径不存在 |
| 08 | 7-Scenes处理数据，配置指向的路径 | [D:/Desktop/Nav3R/data/7scenes](<D:/Desktop/Nav3R/data/7scenes>) | 指定本地路径不存在 |
| 08 | NRGBD处理数据，配置指向的路径 | [D:/Desktop/Nav3R/data/neural_rgbd](<D:/Desktop/Nav3R/data/neural_rgbd>) | 指定本地路径不存在 |
| 09 | 六通道最终模型，配置指向的路径 | [D:/Desktop/Nav3R/experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors](<D:/Desktop/Nav3R/experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors>) | 指定本地路径不存在 |
| 09 | 五通道基线模型，配置指向的路径 | [D:/Desktop/Nav3R/experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors](<D:/Desktop/Nav3R/experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors>) | 指定本地路径不存在 |
| 09 | 六通道训练运行目录 | [D:/Desktop/Nav3R/experiments/phase3_train_20260721](<D:/Desktop/Nav3R/experiments/phase3_train_20260721>) | 指定本地路径不存在 |
| 09 | 五通道训练运行目录 | [D:/Desktop/Nav3R/experiments/train_mvsplat_20260721](<D:/Desktop/Nav3R/experiments/train_mvsplat_20260721>) | 指定本地路径不存在 |
| 09 | MVSplat预训练权重 | [D:/Desktop/Nav3R/mvsplat/checkpoints/re10k.ckpt](<D:/Desktop/Nav3R/mvsplat/checkpoints/re10k.ckpt>) | 指定本地路径不存在 |

## 六、备份验收清单

- ☐ 每个文件记录相对路径、字节数、SHA256、来源主机/仓库revision；保留symlink原指向，并确保备份含实际目标内容、搬迁后可读。
- ☐ 逐面板核对identity集合、条件数、记录数和重复复用关系；完整记录中的导航失败也保留。基础设施失败/重启日志另存，不能混入正式结果或直接删掉。
- ☐ 在备份副本上从原始JSONL重新生成320、983与机制66的当前STOP指标，并核对论文数值；E1/E2从正式配对重算。
- ☐ 从逐序列metrics重算表II，再以冻结权重和数据抽查重建评测。现有重建run_config设置no_save_artifacts=true；如果没有保存逐帧预测，记录这一事实，保留可重跑的输入与权重。
- ☐ 核对论文已安装4张图的文件哈希，确保备份的是最终批准版本；记录图示与实验统计的不同来源。
- ☐ 在第二块磁盘/另一台主机保存独立副本，并核对哈希。仅保存远程路径或同盘目录不是独立备份。

E3峰值显存、E4 confidence intervention、seed42/777全量在线实验在当前稿中不是已完成结果，不纳入“已完成实验资产”计数；已有计划和失败记录可附录保存。

## 七、核对依据

- [paper/icra2027/versions/v030/root.tex](<D:/Desktop/Nav3R/paper/icra2027/versions/v030/root.tex>)
- [paper/icra2027/versions/v030/results.facts.json](<D:/Desktop/Nav3R/paper/icra2027/versions/v030/results.facts.json>)
- [paper/icra2027/versions/v030/IMPLEMENTATION_CHECKS.md](<D:/Desktop/Nav3R/paper/icra2027/versions/v030/IMPLEMENTATION_CHECKS.md>)
- [reports/frozen_reconstruction_candidate_phase3am.json](<D:/Desktop/Nav3R/reports/frozen_reconstruction_candidate_phase3am.json>)
- [publication/objectnav_v187_v189_v191_cpl_20260901/reports/full983_r21_20260908/全量983配对结果与完整性验收报告.md](<D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/reports/full983_r21_20260908/全量983配对结果与完整性验收报告.md>)
- [publication/objectnav_v187_v189_v191_cpl_20260901/reports/CPL机制对照完整66结果_20260905.md](<D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/reports/CPL机制对照完整66结果_20260905.md>)
- [paper/icra2027/versions/v011/new_experiments_20260831/REPRODUCE_COMPLETED_EXPERIMENTS.md](<D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831/REPRODUCE_COMPLETED_EXPERIMENTS.md>)
- [paper/icra2027/versions/v011/new_experiments_20260831/remote_assets/REMOTE_ASSET_MANIFEST.tsv](<D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831/remote_assets/REMOTE_ASSET_MANIFEST.tsv>)
- [paper/icra2027/versions/v011/new_experiments_20260831/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/AUTHENTICITY_RECOVERY_MANIFEST.json](<D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/AUTHENTICITY_RECOVERY_MANIFEST.json>)
- [paper/icra2027/versions/v011/new_experiments_20260831/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/README.md](<D:/Desktop/Nav3R/paper/icra2027/versions/v011/new_experiments_20260831/recovered_versions/objectnav_v182_v187_v189_v191_repro_bundle/README.md>)

完整本地路径表另存CSV；从results.facts.json提取的全部结果来源及本次文件哈希另存JSON。它们是备份准备清单，不是“备份完成”证明。
