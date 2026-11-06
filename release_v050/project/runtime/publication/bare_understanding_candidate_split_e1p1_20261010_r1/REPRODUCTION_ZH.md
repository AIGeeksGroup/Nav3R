# 复现与核验本轮结果

## 现有结果入口

完整结果报告 `RESULTS_ZH.md`，小JSON核验包 `reviewed_artifacts_v1/`。远程原始部署sidecar和状态结果完整保留，点云和权重没有下载本地。

权重与源代码使用原 `runtime/publication/bare_redo_und_readout_20261007_r1/components.json` 固定组件。该加载器在原R4中核验所有组件SHA，当前组件JSON SHA与代码冻结见 `same_run_freeze.json`。本轮未经训练，因此不存在新权重。

必要的只读兄弟依赖包：

- `bare_redo_und_readout_20261007_r1`：原R4、components、路线与GT provenance resolver。
- `bare_depthspin_rerun_20261006_r1/p1_proposals.py`：原冻结proposer，R4载入固定路径和SHA。
- `bare_understanding_aabb_fix_e1p1_20261009_r1/aabb_instrument.py`：标准框额外导出，不改原方法返回值。
- `bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2/score_same_run_v2.py`：固定指标、maxDet和bootstrap评分器。
- `bare_understanding_iou_e1p1_20261009_r1`：panel、完整GT、metrics以及原native缓存。
- components所指向的Sonata、冻结权重、原捕获路线及inflowtx数据。

仅本地新源码不包含全部这些历史源数据；不能声称脱离远程原始数据也能从零复现。它们都在当前远程runtime中，源路径与SHA记录在组件和冻结文件。

## 核验现有数据（无需回放）

1. 查 `same_run_validation.json`：180/36/1010、1461决策、native与旧组一致、原记录回滚无新增。
2. 查 `scoring_r3/scoring_amendment_r3.json`：旧框只是附上同一行旧winner原q，新子簇q未改。
3. 对两结果 `summary.json`：baseline应一致，`scores_mean_v2`指旧标准AABB，`scores_bbox_v2`指新拆分。
4. 用 `verify_results_v1.py` 在新的验证输出目录重算所有状态IoU/AP/Recall。原脚本拒绝覆盖已有 `verification_v1`，若再次核验应机械修改输出目录为新名称并记录新脚本SHA；不得改变公式、GT、阈值或输入。
5. 对照 `verification_v1/verification.json` 中输入SHA、配对净值和CI；保留正负结果。

## 从捕获数据重新回放

所有步骤在 `publication/` 下建立新兄弟目录，例如 `bare_understanding_candidate_split_e1p1_reproduce_<timestamp>`，复制本轮源代码，保证 `HERE.parent` 指向同一个 publication，不能用已有目录。

使用 `physbench_envs/envs/physbench-objectnav-mtu3d/bin/python`：

```text
python -B run_pipeline.py --phase smoke
python -B run_pipeline.py --phase full
```

GPU5资源保护沿用原R4，不绕过。冻结规则和权重不变。原full控制器的已记录接口错误应这样忠实续接：

```text
python -B resume_validation_r2.py
python -B score_resume_r3.py
python -B verify_results_v1.py
```

R2会在原评分wrapper缺q处保留失败记录；R3再把同次legacy原q配给几何框。以上是本次实际完成实验的路径，保留原失败源码以便核验，不假装原路径无故障。正式输出读取 `scoring_r3`，不要读取历史blocked状态推断尚未完成。

## 边界

没有进行新的ObjectNav闭环；新拆分规则改变读出候选，不能自动继承旧导航+3.86pp结果。面板属于探索性，不能在此继续选参数后将结果称为独立未见集性能。下一版调参/训练应使用 official train 与 held-out train，并另立协议。
