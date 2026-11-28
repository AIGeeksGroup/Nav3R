# Nav3R 复现包（当前论文 v053）

这里说明论文的代码、数据和权重存放在哪里，以及如何恢复。原开发服务器之后会被清空，这个目录和下表的 HF 仓库就是保存下来的内容。

本目录原名 `release_v050`，2026-11-28 改为 `release_v053`。v050 之后论文只改了文字和图 2，没有新实验，代码、数据和权重都与 v050 相同，改动见下文“论文 v050 → v053”。HF 存档里的路径（`release_v050/tier1/` 等）没有改名；`restore_from_hf.sh`、`receipts/` 和 `docs/` 里出现的 `release_v050` 指的是这些 HF 路径或当时的目录，保持原样。

## 内容位置

| 内容 | 位置 | 可见性 |
|---|---|---|
| 论文链路代码、配置、预注册和小型记录 | 本目录 `project/`，路径与原项目根目录相同 | 私有 |
| 论文源文件和 PDF | 本目录 `paper_v053/`（当前版）；`paper_v050/` 保留作记录 | 私有 |
| 图 2 生成脚本和素材 | 本目录 `paper_v053/figure_sources/nav3r_pipeline/` | 私有 |
| 一键重算、文件闭包和保存审计 | 本目录 `docs/reports/` | 私有 |
| 第 1 档：完整代码、配置、记录和权重原件 | HF 数据集 `AIGeeksGroup/Nav3R`，`release_v050/tier1/` | 私有 |
| 逐文件 sha256 清单 | 上面的仓库，`release_v050/manifests/` | 私有 |
| 重建训练数据 `data.tar.gz`、评测结果 `eval_results.tar.gz` | HF 数据集 `AIGeeksGroup/Nav3R` 根目录 | 私有 |
| 第 2 档：训练采集、GT 点云、错场景供体库 | HF 数据集 `ZplusM/Nav3R-archive`，`release_v050/tier2/` | 私有 |
| 第 3 档：路线、回放和评分 npz | 上面的仓库，`release_v050/tier3/` | 私有 |
| 第 4 档：conda 环境和源码包 | 上面的仓库，`release_v050/tier4/` | 私有 |
| 补充档：重建依赖 overlay、重建测试输入、被论文链路引用的文件、大型记录、小权重 | 上面的仓库，`release_v050/tier1b/` | 私有 |
| ZPlusM 重建权重、Binary 初始权重、STream3R | HF 模型 `AIGeeksGroup/Nav3R` 的 `nav3r/`、`stream3r/` | 公开 |
| 点分支最终权重 `s1_ft_v2` | HF 模型 `AIGeeksGroup/Nav3R` 的 `nav3r_v050/` | 公开 |
| HM3D、MTU3D、Sonata 等公开资源 | 不在存档里，用 `external_sha256.tsv.gz` 核对重新下载的文件 | 外部 |

HF 模型仓库 `main` 上移除的旧内容仍在历史版本 `e9dbe7a4a8b7760667f4b27f00cf54dc640349b3`，清单见 `hf_public_removed_manifest.json`。

## 只重算论文数字

不需要 GPU，也不需要 HF 数据，只需要带 numpy 的 Python：

```bash
cd release_v053/docs/reports/release_prep_20261105/repro
python recompute_paper_tables.py --bundle bundle --tex ../../../../paper_v053/root.tex --out /tmp/nav3r_recompute
```

对 v053 的运行结果在 `receipts/recompute_v053/`：61 处、307 个数字一致，逻辑 20、冻结 418 全部通过，覆盖 0 遗漏，退出码 0。脚本的协议常数加了 v053 的 `360\!\times\!640` 写法，对 `paper_v050/root.tex` 仍然通过。

## 论文 v050 → v053

只改文字和图 2，数字、表格数据和其余图片不变（`paper_v053/` 与 `paper_v050/` 的模板、参考文献和图 1、3、4 逐字节相同）。

| 位置 | v050 | v053 |
|---|---|---|
| III-D 第一句、式 (4) | 用预测内参 $\widehat K_t$ 反投影，配点图头置信度 | 用已知传感器内参 $K_t$ 反投影预测的轴向深度，配深度头置信度 |
| 导航协议 | $640\times360$ RGB-D | $360\times640$ RGB-D（宽×高） |
| 式 (6) | 含 $\mathbf 1[t\geq4]$ | 去掉该项；表 VI 图注注明计数包含前四次决策中不起作用的插入 |
| 定性结果段 | the same indoor sequence | an HM3D indoor sequence |
| 图 2 | 面板 (c) 是旧方法的层间注入结构 | 按式 (6)、(7) 重画：冻结策略整体运行，门控 $q\geq0.6$、$q>P(\ell^\star)$，否则使用冻结输出；生成脚本见 `paper_v053/figure_sources/nav3r_pipeline/`（reportlab 5.0.1，需要 Windows 的 Times New Roman 字体） |

## 恢复完整项目

```bash
bash release_v053/restore_from_hf.sh /path/to/new_empty_dir
```

看到 `RESTORE_OK` 才算成功。恢复后约 190 GiB，下载约 102 GB。脚本需要 `hf`、`zstd`、`tar`，账号要能读两个私有仓库。

重跑实验还需要：

1. 把恢复目录放回原路径，或用 bwrap 绑定到原路径。脚本写死了绝对路径、GPU 编号和部分 sha 断言。
2. 放回 `external_sha256.tsv.gz` 列出的公开模型和 HM3D 文件。HM3D 需要自行申请授权，原服务器的资产来源记录见 `docs/reports/release_prep_20261105/wipe_audit/WIPE_SAVE_LIST_ZH.md`。
3. 安装 NVIDIA EGL 配置和 `jq`。原系统环境见本目录 `system_snapshot.txt`。

## 表 II

- 复现环境要用 `runtime/publication/nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912/`。不加这个 overlay 时，E4 评测器在 `in_domain.py:853` 段错误（numpy 2.0.1 与 open3d 0.17）。
- 33 个序列的输入包在 HF 私有数据集 `ZplusM/Nav3R-archive` 的 `release_v050/table2_inputs/`（71 MB，版本 `57feee850a2b79574ae857fd807071a77e579069`）。包内零字节文件是帧计数占位，只能用于这 33 个序列。完整原数据是 `data.tar.gz`（36.5 GB）。
- Binary 权重要用公开初始权重和 `nav3r_binary5_retrained_baseline_20260912` 的 adapter 重建，脚本是 `restore_adapter_weight.py`。`external_sha256.tsv.gz` 里的 `restored_from_hub.safetensors` 不在 HF 上。
- 论文印刷的表 II 来自 7 月运行。2026-11-06 在现有环境完整重跑 33 个序列：六项增益全部为正，变化不超过 0.04 个百分点，逐序列胜负数与 7 月相同；12 个印刷值有 10 个在四位小数上不同，相对差最大 0.146%。Binary 原权重已丢失，重训版本与 9 月全量记录逐位一致。详情见 `receipts/trials/table2/full/`。

## 重跑时的注意事项

- 结果不保证逐位相同。PTv3 有运行间噪声，比较时要留容差。
- 部分脚本写死了 GPU 编号（如 4–7），GPU 少于 6 块的机器要改脚本。
- 2026-10-28 删除的观测帧无法直接重新评分已冻结的主动实验运行；重跑采集时会重新生成，试跑中帧文件的 sha 与冻结清单一致。

试跑详情见 `receipts/trials/`。

## 无法恢复的内容

- 五通道原权重和 Phase 2 权重已丢失，表 II 的 Binary 列只能用重训版本。
- 重建模块无法精确重训：帧渲染脚本没找到，训练时的准确代码没有保留。
- 2026-10-28 删除的观测帧只能重渲染，论文结论只读评分文件，不受影响。
- 重跑不保证逐位相同。真机实验（图 3）不能复现。

完整说明见 `docs/reports/release_prep_20261105/wipe_audit/WIPE_SAVE_LIST_ZH.md`。
