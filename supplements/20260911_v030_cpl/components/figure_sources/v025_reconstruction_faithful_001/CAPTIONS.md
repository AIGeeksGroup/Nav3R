# Candidate captions (not inserted into the paper)

## A. Faithful kitchen / original skeleton imagery

**English.** CC-STream3R conditions the causal STream3R backbone on geometric hints. A separate tokenizer embeds depth, validity, and confidence; validity- and confidence-weighted gating adds the resulting hints to frozen RGB encoder features before special-token concatenation. Shared self- and causal-attention blocks propagate information through a growing memory cache and predict global point maps and local depth, each with confidence. Reconstruction benchmarks obtain hints from the frozen MVSplat prior, whereas online ObjectNav uses validity-masked sensor depth and bypasses MVSplat. The layout and kitchen visualizations are retained from the ICLR backbone illustration; the architecture is updated, but these scene insets are not new CC-STream3R experimental outputs.

**中文逐字审阅。** CC-STream3R 以几何提示对因果 STream3R 主干进行条件化。一个独立的词元化器嵌入深度、有效性和置信度；在特殊词元拼接之前，有效性与置信度加权门控将所得提示加到冻结的 RGB 编码器特征上。共享的自注意力与因果注意力模块通过不断增长的记忆缓存传播信息，并预测全局点图和局部深度，二者均带有置信度。重建基准从冻结的 MVSplat 先验获得提示，而在线 ObjectNav 使用有效性掩蔽的传感器深度并绕过 MVSplat。布局和厨房可视化保留自 ICLR 骨架示意；结构已经更新，但这些场景小图不是新的 CC-STream3R 实验输出。

## B. Same architecture / archived CC imagery

**English.** CC-STream3R augments frozen RGB encoder features with separately tokenized, confidence- and validity-gated geometric hints before causal reconstruction. The cache carries past-view tokens across the shared decoder. RGB frames and point-cloud panels come from an archived five-view CC-STream3R run on the illustrative HM3D training scene DoSbsoo4EAg. Global panels use the evaluator's scale/shift-aligned point-head outputs; local panels show axial depth derived from the stored metric geometry. The two- and five-view reconstructions are cumulative subsets of that same run, with a fixed display projection and the same five-view MVSplat prior, not separately evaluated online prefixes. Confidence is an output of the model but was not retained in the archive and is not visualized here. This figure illustrates the data flow, not quantitative or held-out reconstruction performance.

**中文逐字审阅。** CC-STream3R 在因果重建之前，以独立词元化、经过置信度与有效性门控的几何提示增强冻结的 RGB 编码器特征。缓存通过共享解码器传递过去视图的词元。RGB 帧和点云面板来自 CC-STream3R 在用于示例的 HM3D 训练场景 DoSbsoo4EAg 上运行所得的五视图存档。全局面板使用评估器经过尺度与平移对齐的点预测头输出；局部面板展示从存储的度量几何推导出的轴向深度。双视图和五视图重建是同一次运行的累积子集，采用固定的显示投影和相同的五视图 MVSplat 先验，并不是分别评估的在线前缀。置信度是模型的输出，但未保存在存档中，因此此处不予可视化。本图说明数据流，而非定量或留出集重建性能。
