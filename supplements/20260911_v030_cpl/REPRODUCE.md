# 从原始记录核验论文（CPU）

建议Python3.10+、NumPy；下载数据额外需要 `huggingface_hub`。不要运行历史 launcher 来做数值复算。

Windows用户注意恢复包含长路径：克隆时使用 `git -c core.longpaths=true clone --branch 20260911 ...`，并在独立克隆中设置 `git config core.longpaths true`。否则Git可能把实际存在的深层文件错误报告为删除。GPU推理仍使用Linux环境。

## 1. 核验代码

```bash
cd supplements/20260911_v030_cpl
python tools/verify_code.py
```

## 2. 在研究服务器恢复资产

先确认 `provenance/HF_RELEASE_STATUS.json` 的 `status` 为 `verified`；否则数据尚未发布完整。当前采用 `RELEASE_SCOPE.md` 的精简范围，原116.8GiB训练缓存和新增视频不随包上传。下方涉及旧全量备份的说明仅解释恢复器通用能力，不能用来推断本次提供了这些资产。

先 `hf auth login`，账号须能访问私有 `AIGeeksGroup/Nav3R`。从发布回执 `provenance/HF_RELEASE_STATUS.json` 取**固定commit SHA**作为下列 `HF_REVISION`，不要默认用可变main。

```bash
python tools/materialize_assets.py --revision "$HF_REVISION" \
  --asset-root /data/nav3r_v030 \
  --group table_iii_primary320 \
  --group table_iv_full983_and_figure4_mechanism66 \
  --group section_vi_d_diagnostics
```

恢复器按完整manifest构造原 `runtime/` 相对布局，从旧HF固定commit复用同SHA资产，新文件读取分组tar。每个归档和恢复文件均校验SHA；遇冲突不会覆盖。此步骤不要在不希望存放数据的办公本机执行。

默认不写出 `.mp4`，但tar分片可能包含视频，下载体积并不因此等比例减少。需要看视频时加 `--include-videos`。只核验论文数字不需要116.8GiB训练缓存；要离线训练复现时另选 `section_iv_e_navigation_training`。

## 3. 一条命令复算

```bash
python tools/reproduce_paper.py --asset-root /data/nav3r_v030 \
  --output /data/nav3r_v030_reanalysis_run1
```

输出目录必须不存在。程序读取manifest指定的原JSONL（而不是遍历所有失败目录），检查来源SHA、complete状态、唯一身份、selection、显式STOP及动作一致性。随后复算表II/III/IV、图4和E1/E2的STOP指标。主要CI调用随包冻结的同一分析函数，图4复算完整配对场景bootstrap。最后生成 `verification.json`，发现缺失/不一致直接失败，不把缺失STOP当false。

预计CPU数值复算约5–10分钟，取决于磁盘读取及bootstrap性能；不是一次新的导航实验。

## 4. 原始分析器的定位

- 表III/E0与E1/E2原命令：`components/diagnostics/REPRODUCE_COMPLETED_EXPERIMENTS.md`。
- 表IV：`components/cpl_remote/scripts/analyze_cpl983_paired_r22b.py` 和 `analyze_cpl983_stop025.py`；本地历史副本可能叫`...r22.py`，以实际文件和哈希为准。
- 图4：`components/cpl_remote/scripts/analyze_cpl66_stop025.py`。

这些历史程序含原主机绝对路径，作为不可变证据保留；统一工具做路径映射，不修改原文件/指标/阈值。路径不能简单替换后直接覆盖原输出。

## 5. 论文排版

`paper/v030/root.pdf` 是指定稿件的原件。重新编译可用其README中的Tectonic命令，保留figures/class/bib一起。图4生成器使用Windows字体，跨平台需提供合法字体并调整字体路径；字体/排版差异不改变数值。图3为批准的真实案例图，不是attention可视化。
