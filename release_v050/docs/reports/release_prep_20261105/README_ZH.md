# Nav3R 发布准备 · 第 1 步（2026-11-05）

本步只做核对和生成清单，**没有上传或公开任何内容**。服务器上只读取已有文件，新产物都在 `publication/release_prep_20261105_r1/`。

文件闭包和重建核对针对 v049 完成。之后论文按问题清单改成 v050（只改表述，没有改实验结果），一键重算已改为核对 v050。

| 任务 | 结论 | 文档 |
|---|---|---|
| 1. 完整文件清单 | 完成。8,193 个文件逐一记录；未分类的活引用为 0；比原清单多查出 7 类依赖 | [file_closure/CLOSURE_REPORT_ZH.md](file_closure/CLOSURE_REPORT_ZH.md) |
| 2. 一键重算 | 完成。307 个数字全部从逐回合、逐状态数据重算一致 | 本文第 2 节 |
| 3. 重建训练核对 | 完成核对，**结论不乐观**：目前第三方无法复现表 II，也无法重训重建模块 | [recon_check/RECON_AUDIT_ZH.md](recon_check/RECON_AUDIT_ZH.md) |
| 附：论文问题 | 核对中发现 7 处表述问题；第 2–7 处已在 v050 修改，第 1 处按作者决定保留 | [PAPER_ISSUES_ZH.md](PAPER_ISSUES_ZH.md) |

## 1. 目录

```
README_ZH.md               本文
PAPER_ISSUES_ZH.md         论文表述问题清单
file_closure/              文件闭包
  build_file_closure.py    工具（服务器上运行，只读）
  closure_roots.json       论文结果 → 实验包的映射、显式依赖、外部引用分类规则
  CLOSURE_REPORT_ZH.md     结果与说明
  outputs/                 closure_files.tsv 等输出
repro/                     一键重算
  build_results_bundle.py  从原始记录生成结果包（服务器上运行，只读）
  recompute_paper_tables.py  重算并核对
  test_recompute.py        反向测试
  bundle/                  结果包（11.4 MB）
  outputs/                 重算结果、核对明细、测试结果
recon_check/               重建训练核对
```

## 2. 一键重算

只需要 Python 和 numpy，几分钟跑完，不需要 GPU、HM3D 或服务器：

```bash
python repro/recompute_paper_tables.py --bundle repro/bundle --tex paper/icra2027/versions/v050/delivery/root.tex --out repro/outputs
```

**范围**：表 I、表 III–VI，以及摘要、理解、导航、消融、结论里的全部结果数字。表 II 和 Data/Training 段不在结果包内（见第 4 节）。

数字个数由工具输出的 `claim_numbers` 给出。此前报告的 299 用的是另一种数法；同样的 60 串按现在的规则是 304 个，新增配对数这一串后是 307 个。

**四层检查，全部通过才返回 0：**

| 检查 | 内容 | 结果 |
|---|---|---|
| 论断串 | 重算后按论文格式生成 LaTeX 字符串，要求逐字出现在 `root.tex` | 61 串 / 307 个数字，全部一致 |
| 逻辑论断 | 把"不显著""低于 MTU3D"这类文字判断变成可执行条件 | 20 条全部成立 |
| 冻结交叉核对 | 重算值与实验结束时冻结的分析文件比较，差值 ≤ 1e-9 | 418 项全部一致 |
| 覆盖扫描 | 受检章节里每个数字必须是论断或列明的协议常数 | 无遗漏 |

**反向测试**（`test_recompute.py`，9/9 通过）：检查器必须在出错时失败。

| 测试 | 操作 | 结果 |
|---|---|---|
| baseline | 正常运行两次 | 通过，两次结果逐字节相同 |
| old_paper | 换成 v049 文本 | 只失败 1 处，即 309--315 |
| older_paper | 换成 v048 文本 | 失败 7 处，全部指向 31.2、61.1 和 309--315 |
| paper_digit / paper_text | 改表格或正文的一个数字 | 失败 |
| nav_episode | 翻转一个回合的成败，并重新签名 | 失败 |
| fixed_state / active_state | 改一个状态的分数，并重新签名 | 失败 |
| manifest | 改数据但不重新签名 | 被拒绝 |

**统计实现**逐字沿用原分析脚本。三个实验的估计量不同，各用各的：导航是拼接重采样场景的 bootstrap（种子 20261007）；固定轨迹是场景比率估计量加多项式权重（种子 42）；主动探索是场景汇总 bootstrap（种子 42）。环境：本地 numpy 2.0.2，服务器原分析 numpy 2.0.1，冻结核对全部一致。

**结果包内容**（`repro/bundle/`）：只有标识符和指标，没有帧、点云或其他 HM3D 几何数据。

| 文件 | 行数 | 内容 |
|---|---|---|
| `nav_episodes.jsonl.gz` | 12,000 | 12 组 × 1000 回合的成败、SPL、DTG、步数、写入和插入计数 |
| `nav3r_updates.jsonl.gz` | 252,304 | Nav3R 每次写入的接受情况和深度误差 |
| `nav_first752.json` | 752 | 预注册中期分析的配对回合 |
| `nav_rerun_720.jsonl.gz` | 720 | 重跑与正式运行的结果对比 |
| `und_fixed_states.jsonl.gz` | 23,450 | 固定轨迹逐状态分数（已发表、开发面板、10 个对照组） |
| `und_active_states.jsonl.gz` | 18,608 | 主动探索逐状态分数（MTU3D、Nav3R、7 个对照组） |
| `und_ext360_active_episodes.jsonl.gz`、`und_ext360_osg_last.jsonl.gz`、`und_single_instance_pairs.jsonl.gz`、`ext360_selection_order.json` | – | 正文披露的早期读出（+1.39、−10.6、−3.93） |
| `frozen/` | 11 个文件 | 实验结束时的分析文件，只用于交叉核对 |
| `MANIFEST.json` | – | 全部文件的 sha256 和构建脚本 sha |

结果包由脚本确定性生成：`repro/build_results_bundle.py OUT_DIR`，服务器上的最终版本是 `results_bundle_r3`。

## 3. 这一步新确认的事实

- 论文表 I、III–VI 和相关正文数字全部可从原始结果重新得到。v049 的结果数字没有错误；需要修正的只有配对数范围 311--315（v050 改为 309--315）。
- "没有插入的回合与 MTU3D 成败相同"成立：10 个组差异都是 0。
- 重跑 720 回合：成败 720/720 一致，动作序列 713/720 一致。
- 部署用的重建权重 sha `68d30653…` 与 HF 公开文件一致（服务器文件已重新计算 sha）。
- 点分支初始化用的 R2 点头只用了 S2 训练场景，点分支各阶段使用同一划分，没有验证集泄漏。

## 4. 未覆盖的范围

- **表 II 和 Data/Training 段的数字**不在一键重算内。表 II 由重建核对另行检查（12 个数值和 6 个增益与存档的 metrics 一致）；Data/Training 段的数字（如 5,170 个点云、0.936 AUROC）**没有做自动核对**。
- **重算不等于重跑**：这里证明的是"论文数字和保存的实验结果一致"，不是"实验重跑后会得到相同结果"。重跑的可复现性见 `reports/release_plan_20261028/RELEASE_MANIFEST_ZH.md` 第 5 节。
- 文件闭包的 import 分析是静态的，动态加载的模块可能漏掉；要在干净环境里实际跑一次才算最终验证（属于第 3 步）。

## 5. 需要决定或确认

见 [PAPER_ISSUES_ZH.md](PAPER_ISSUES_ZH.md) 和 [recon_check/RECON_AUDIT_ZH.md](recon_check/RECON_AUDIT_ZH.md)。最紧急的一项：**确认 HF 私有数据集 `AIGeeksGroup/Nav3R` 的 `data.tar.gz` 还在，并做备份**，它可能是重建数据的唯一副本。
