# 重建原始输入与图1–3的再现契约

## A. 表II HM3D：当前找到的不是完整数据集

新机此前转存的 `processed_hm3d` 共1063个文件，119,440,925字节，本次打包前全部与原转存manifest SHA一致。它不能被描述为完整的3R-HM3D 63场景/10,267帧。

|场景|现存情况|max_views=8, kf_every=1|
|---|---|---|
|QHhQZWdMpGJ|105组RGB/Depth/K/Pose及序列metadata|00000,00015,00030,00045,00059,00074,00089,00104 全部存在|
|Qpor2mEya8F|299 RGB+相机，141 depth及metadata|00000,00043,00085,00128,00170,00213,00255,00298；后四张depth缺失|
|bCPU9suPUw9、eF36g7L6Z9M、q5QZSEeHe5g、uLz9jNga3kC|空目录，无可用RGB序列|不能评估，不能从空列表当作通过|

原评估器先取 `new_scene_metadata.npz['images']`，没有metadata时才按RGB文件名排序，再 `kf_every` 下采样并用 `rint(linspace(0,n-1,8))` 选帧。**不得在缺失目录上自动改变帧选择来逃过错误**。Depth以毫米PNG读取后除1000；cam NPZ必须含 `pose` 与 `intrinsics`，并使用原crop/resize函数。

恢复子集后参见 `contracts/reconstruction_input_contract.json`。单例测试明确选完整输入的QHh，而不是挑好结果；脚本为 `tools/run_reconstruction_check.py`。冻结六通道权重、输入相机评估、无训练/调参。正式六场景和训练的原始轨迹缺失仍需追溯；公开HM3D GLB本身不能唯一确定它们。

用户已允许新机生成缺失数据：有原始K/Pose、渲染配置和对应场景时可先在已有帧上验证RGB/Depth一致再补缺帧。没有原始轨迹时只能生成**另行标识的新复现实验数据集**；不能冒充旧表II输入或直接覆盖论文指标。五通道训练后置，不能为补权重而偷偷换训练集。

### 单例环境预检与隔离依赖

2026-09-12独立运行暴露了现有环境未安装`skvideo`以及MVSplat延迟导入的`wandb`。前两次运行在加载阶段退出，不能计作性能失败或成功。新增独立依赖目录，不修改共享环境或冻结源码：

```bash
PY=/path/to/physbench-nav3r-reconstruction/bin/python
OVERLAY=/data/physbench_reconstruction_dependency_overlay
$PY -m pip install --no-deps --target "$OVERLAY" -r reconstruction_overlay_requirements.txt
CODE=/path/to/supplements/20260911_v030_cpl/components/reconstruction_frozen_release
export PYTHONPATH="$CODE:$CODE/stream3r:$CODE/mvsplat:$OVERLAY"
WANDB_MODE=disabled $PY tools/preflight_reconstruction_imports.py --output /data/reconstruction_import_audit.json
```

预检包含实际MVSplat编码器的延迟导入及Open3D/NumPy数组往返，不只是`--help`。通过后再执行`tools/run_reconstruction_check.py`，提供`--code/--data/--weights/--mvsplat/--output/--gpu 5 --dependency-overlay "$OVERLAY"`；输出必须为新目录。此依赖覆盖层不是原训练环境逐包复刻；数值对照另行报告，不能仅凭导入成功宣称表II重现。

## B. 外部27序列：不用重传公开数据

原 manifest：`../20260911_v030_cpl/components/diagnostics/configs/nav3r_external_blind_v1.json`；其SHA为 `7dec5cad207be8a42220f461e782b7fae8b5756cad7c4883488b6b12628d3046`。

上游STream3R提供[公开预处理评估集](https://huggingface.co/datasets/yslan/pointmap_regression_evalsets/tree/main)：需要 **7scenes.tar.gz**（不是名字相近的7-scenes.tar.gz）和 **neural_rgbd.tar.gz**。

```text
7scenes.tar.gz   SHA256 66b05f2aa52ca517fff2bd565371e2987d045b46f643a583c0887171e317f484
neural_rgbd.tar.gz SHA256 d226569c1473882ef076b883b684688cb2d116c92b0b337f5a4768d1f979a318
```

在服务器用 `hf download yslan/pointmap_regression_evalsets 7scenes.tar.gz neural_rgbd.tar.gz --repo-type dataset --local-dir /data/public_evalsets` 获取，校验上述SHA；使用版本改变时必须比较内容，不能只比较文件名。选7Scenes18条序列，间隔200；NRGBD9条序列用原manifest固定indices，按原 `poses.txt` 四行一帧。`external_selected_input_contract.json`包含330个真正必需文件的字节数/SHA及完整selection，不上传这些公开图像。

用原 `components/diagnostics/code/validate_e4_external_inventory.py` 检查完整公开目录和27序列帧数，然后按 `external_selected_input_contract.json` 验证所选文件SHA。前者检查完整数据与选择逻辑，后者检查具体内容。以上现有新机公开数据已通过，不等于本次重新运行27条推理。

## C. 图1–3：源数据与排版分别验收

新HF `static_figures.tar.gz` 解包后 `figures/` 包含：

- 图1：`teaser_stream3r_20260906/scene_reselect_v09/bundles/livingroom_source`、`calibrated_data`及选择、视角和相机数据；45帧原始/校准点云。使用scene WhNyDTnd9g5；图示阶段0/6/44，RGB索引0/1/3/6/37/44。不是新导航效果样本。
- 图2：`figure_candidates/v025_reconstruction_full_outputs_003/remote_outputs/full_predictions.npz`及export manifest。SHA为 `2498873affe033a471d2067f532c9ced5e8c9bc496d46cd7573204061ce9847a`，保留完整5视图RGB、points、depth、confidence、predicted camera/K等。图中增量大面板是同一次离线推理的子集，不是重新声明成在线实时结果。
- 图3：`figure_candidates/v030_fig3_densecase_20260908`固定shortlist12，case_04_chair_mL8ThkuaVTM，step43、candidate24；cloud42、obs35/42、原record和audit。球半径0.5/1.5/3m的累计点数严格为5991/38807/82467；它不是被最终采用的导航waypoint，也不是attention权重可视化。

`tools/verify_figure_inputs.py` 对固定图2 SHA、图3真实候选/准入事件/坐标/邻域计数、图1所有45帧点云与相机数实际检查通过。没有生成AI图像或补洞。

作图源码保留在旧包 `components/figure_sources/`，将其复制到**新的工作目录**，保持以下对应关系并把增补输入覆盖到缺失位置（同名文件先比较SHA，冲突不得覆盖）：

```text
work/paper/icra2027/teaser_stream3r_20260906/  <- 原同名源码 + 新同名输入
work/paper/icra2027/figure_candidates/        <- 原各候选源码 + 新figure_candidates输入
```

图2运行 `v025_reconstruction_full_outputs_003/draw_full_outputs.py --round 1`；图3先运行 `v030_fig3_densecase_20260908/prepare_assets.py` 再 `v030_fig3_refined_20260909/build_candidate.py --round reproduced`。图1源链为scene_reselect_v09→nav3r_teaser_v11→clean_v14（文字清理），完整历史builder保留原选择和相机；应使用已发布来源说明，不重新挑帧。

旧PDF生成器指定Times/SimSun的Windows字体路径。若研究服务器无这些字体，可自备有许可的字体或显式替换字体路径生成布局近似版；必须记录排版变化，不能宣称PDF二进制SHA相同。**数值/点云源证据验收不依赖字体**。最终论文PDF/SVG本来已经发布，可直接用于查看和排版；原始数据重绘和成品文件核验是两项不同验证。

本次不上传视频，不把静态图示的成功case当作额外统计样本，不修改论文数值。
