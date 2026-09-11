# Matched real-output reconstruction figure

## English caption

**CC-STream3R conditions causal reconstruction on geometric hints.** A separate tokenizer encodes depth, validity, and confidence, and gated hint tokens are added after RGB encoding. The causal decoder carries memory across observations and predicts global point maps, local depth, and their respective confidence scores. All scene insets show matched real outputs from a five-view CC-STream3R run on HM3D training scene DoSbsoo4EAg; they illustrate the architecture rather than constitute held-out evaluation. The right-hand panels accumulate the first two and all five global point maps using a common projection and display range. Camera frustums use the predicted intrinsics and poses. Confidence colors use a logarithmic scale shared across views within each head; these scores are not calibrated probabilities. The input patch grid is schematic. The offline MVSplat prior is fixed for this five-view clip, so these accumulated subsets are not separately inferred online prefixes.

## 中文逐字审阅图注

**CC-STream3R 以几何提示为条件进行因果重建。** 独立的词元化器编码深度、有效性和置信度，门控后的提示词元在 RGB 编码后相加。因果解码器在观测之间传递记忆，并预测全局点图、局部深度及其各自的置信度分数。所有场景插图均展示 CC-STream3R 在 HM3D 训练场景 DoSbsoo4EAg 上一次五视图运行中的配套真实输出；它们用于说明结构，而不构成留出集评估。右侧面板采用共同的投影与显示范围，分别累积前两个和全部五个全局点图。相机视锥使用预测的内参和位姿。置信度颜色采用在每个预测头内部跨视图共享的对数尺度；这些分数并非经过校准的概率。输入图像块网格为示意。离线 MVSplat 先验对这个五视图片段保持固定，因此这些累积子集不是分别推理得到的在线前缀。

## Source and interpretation notes

- `global-illustration-*`, `conf_global-illustration-*`: direct `world_points`, `world_points_conf`, projected from the same point positions; observed RGB colors or predicted confidence colors.
- `local-illustration-*`, `conf_local-illustration-*`: direct `depth`, `depth_conf`, not axial depth recovered from another saved geometry field.
- `incremental-render-2/5`: direct **global point-head** maps accumulated. These panels intentionally follow the original ICLR point-head visualization; they do not visualize the benchmark evaluator's separate depth-unprojection/scale-shift/metric error pipeline.
- Existing evaluator geometry (`pts_all`, `metric_pts_all`) was also reproduced and compared; it matches the old artifact exactly. It is preserved in the full NPZ but is not silently substituted for point-head outputs in this figure.
- Predicted camera frustums are genuine native vector lines computed from same-run K and world-to-camera extrinsics. Their display-plane distance is 0.11 times the longest global point extent; this is a visualization size, not an estimated object distance.
- Depth uses a shared linear grayscale interval across the five views. Each confidence head uses its own global min/max over the five views and a shared sequential logarithmic color mapping. Full numeric ranges are recorded in each round's contract JSON. No quality-threshold filtering, mesh completion, inpainting, per-frame contrast optimization, or GT-point replacement was performed.
- The scene is a real doorway/wall/floor sequence. It is not the kitchen shown in the old ICLR PNG; the layout is reproduced, not the old kitchen geometry.

## Remote isolation and verification

Remote directory: `/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/v025_cc_full_export_20260905_003`.

The entire original filesystem was mounted read-only using bubblewrap. Only the fresh run directory was writable, including all caches and temporary files; networking was disabled for inference. No package install, weight update, source-file edit, or old-result overwrite occurred. The original evaluator was read and instrumented in memory at its artifact-export boundary, then stopped before the unnecessary metric/PLY export stage. The hook did not change the forward pass.

The same 20260010 preprocessing seed, model checkpoint, five input frames, causal mode, fixed MVSplat prior, and input_both camera protocol were used. All nine fields shared with the old NPY match exactly (maximum and mean absolute differences zero). SHA-256 and mtime checks match before/after for 21 original files, including evaluator, both checkpoints, old output/config, and all scene inputs. Raw receipts are in `remote_outputs/`.

Checkpoint SHA-256: `68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1`.

This is an author-review figure package. No paper version or Overleaf project has been replaced.
