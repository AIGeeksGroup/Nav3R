# v030 论文复现增补：输入数据、缓存生成与当前验收状态

这是对 `../20260911_v030_cpl` 和历史复现包的**增量补充**，不覆盖旧目录、实验记录或checkpoint。以论文 v030 为范围；五通道 Binary 权重按用户要求最后处理。

## 从哪里开始

1. **核验论文数值**：使用旧补充包冻结分析器与固定HF版本，命令见下文。表II/III/IV、图4、E1/E2及重建准入统计已独立重算通过。
2. **重新生成导航缓存/训练输入**：读 [CACHE_REGENERATION_ZH.md](CACHE_REGENERATION_ZH.md)。自有数据与公开依赖分开获取，不上传约136GiB供体缓存或约117GiB训练特征缓存。
3. **重建输入与真实静态图**：读 [RECONSTRUCTION_AND_FIGURES_ZH.md](RECONSTRUCTION_AND_FIGURES_ZH.md)。静态点云/深度/相机数组不是视频，本次单独补齐可取得的必要切片。
4. **是否全部可复现**：以 [STATUS.json](STATUS.json) 和后续验收回执为准，不用“已上传”替代模型运行或训练验收。
5. **最新发布验收**：读 [20260912_HF历史分片清理与补充发布验收_ZH.md](20260912_HF历史分片清理与补充发布验收_ZH.md)。补充包现已发布并从HF独立恢复全部1,325个文件；此前GPU单场景核验及额度失败记录仍保留。

## 发布范围与尚未闭合项

|项目|本增补处理|验收边界|
|---|---|---|
|v49供体再生成|600回合选择、15片原始records/labels/provenance、索引、上游依赖表、生成与全库审计命令|没有上传6640个特征缓存；同协议再采集不保证与历史逐位一致|
|v177→v182再训练|补采集策略权重及报告，连接既有r2数据/三种子权重和两阶段训练器|尚未从空白机器重新完成600条采集和三种子训练|
|图1–3源数据|45帧图1源点云、图2完整输出NPZ、图3固定候选的点云/观测/记录|原始数组、SHA及几何计数通过；排版依赖字体，不声称PDF逐字节一致|
|表II外部27序列|精确序列/帧选择、330个必需文件SHA；公开输入自行获取|不是新做27序列网络推理|
|表II HM3D/表I训练数据|发布新机现有预处理子集及明确缺失契约|**不能冒充完整63场景**：只有一个测试场景当前8帧齐备，另一个缺深度，四个测试场景没有RGB/轨迹；完整训练原始集缺失|
|五通道Binary|本地训练配置已找到，按用户要求延后|尚未重训；新权重即使指标接近也不是原SHA的checkpoint|

因此当前仍不能对外声称“论文所有训练及测试从头复现已通过”。已发布的历史数值有可核验原始记录；缺失原序列不能由GPU算力自动恢复，也不能用重新采集的不同轨迹冒充原输入。

## 三组补传资产

HF目标新前缀：`experiments/nav3r_v030_repro_completion_20260912`，不改已有文件。

**2026-09-12最新上传状态：已发布并核验通过。** 用户明确授权永久删除此前回退的唯一4,294,502,400字节历史LFS分片后，约583MiB补充包成功提交到固定HF版本 `d8345658943f3adda9f36f6eb1276a7c1194294a`。从全新服务器缓存实际下载、解包并校验1,325/1,325个文件通过；原main的2,633个路径均未删除或修改，Git历史没有重写。见 [发布与独立恢复回执](evidence/completion_published_verification_20260912.json)。此前额度拒绝的[历史回执](evidence/completion_hub_after_rejection_20260912.json)仍保留，不代表当前状态。

|归档|压缩字节|用途|
|---|---:|---|
|cache_regeneration.tar.gz|132,136,373|本项目供体采集记录、选择、索引、必要历史适配器；没有大特征缓存|
|static_figures.tar.gz|364,013,071|论文真实静态图源数组及少量帧，不含视频|
|reconstruction_test_inputs.tar.gz|114,750,287|现有预处理子集；**不是完整重建数据集**|

三组合计610,899,731字节，约582.6MiB；`asset_manifest.json`列出1325个文件的大小、SHA及归档映射。自有数据/权重只保留在研究服务器与HF，Git只含代码/文档/元数据。

下载到研究服务器（以下使用已核验的固定数据commit）：

```bash
python tools/restore_completion.py --revision d8345658943f3adda9f36f6eb1276a7c1194294a --output /data/nav3r_v030_completion
python tools/verify_figure_inputs.py --assets /data/nav3r_v030_completion --output /data/figure_input_audit.json
```

恢复器要求新目录，校验归档SHA和全部解包文件SHA，拒绝覆盖、路径穿越和非普通tar成员。只验证特定组可重复指定 `--group static_figures` 等。`--local-package`用于服务器上已经备好的归档，不访问HF。

## 独立核验已有论文数值

在固定GitHub main `fceadb7b6e141636f05e1ac31ec6c2f4268b784d` 对应代码中执行：

```bash
cd supplements/20260911_v030_cpl
python tools/verify_code.py
python tools/materialize_assets.py --revision 51538542907802c566f5f1cf7dfaa49e36729c16 --asset-root /data/nav3r_v030_original_evidence
python tools/reproduce_paper.py --asset-root /data/nav3r_v030_original_evidence --output /data/nav3r_v030_recomputed
```

先前已完成6474代码文件校验和1827数据文件恢复；正式STOP口径的983对比为baseline399/983、正确点云493/983。本增补不改变这些结果或阈值。

**旧说明状态订正**：旧包 `HF_RELEASE_STATUS.json` 中SSH不可核验/未上传、部分说明中的HF上传失败、包含大训练缓存等文字是历史状态。本增补明确替代这些发布状态断言；旧文件本身保留。四组精简实验数据已经在上述HF固定commit通过实际下载恢复，不需要等待旧回执变为verified。

仓库目前为private，复现者需有两个仓库访问权限及公共数据授权；本次不改变可见性、不自动合并PR。无需上传视频，已存在的视频不删除。
