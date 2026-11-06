# 身份头流水线 v2.1：train600 + sup145 合并（2026-10-07）

本文件是 `README_ZH.md`（v2）的增补。v2 的所有文件都**没有修改**，v2.1 只新增文件。

## 为什么要 v2.1

v2 的行数外推约 5,100 行（CI 4,300–6,200），离"≥ 5000 行"的门槛很近。用户因此批准补采 `bare_redo_train_capture_sup_20261007_r1`：

- 在 train600 的 145 个场景上，每个场景再采 1 个 train 回合，共 145 个；
- 协议与主采集完全相同；
- arm 为 `cap_sup`，run 目录为 `runs/cap_sup_chunk*`，输出格式相同。

按 `PREREG_SUP_CAPTURE_ZH.md`：

- 身份头流水线（打包 → 严格标签 → 训练 → θ_D）使用 **train600 + sup145 的并集**；
- 所有门槛不变，在并集上检验；
- 分区按 S2 场景划分，因此不受影响；
- 确认规则 C、M1/M2、P1/S1、M5 都不使用 sup145。

## 新文件

| 文件 | 作用 |
|---|---|
| `pack_q_rows_v2_1.py` | 多来源打包。每个来源写成 `NAME=采集根:run目录glob`。默认是 `main=…/bare_redo_train_capture_20261007_r1:cap_train_chunk*` 和 `sup=…/bare_redo_train_capture_sup_20261007_r1:cap_sup_chunk*` |
| `relabel_strict_v2_1.py` | 严格标签。回合 selection 改从 q 行文件的 provenance 读取，并复核 sha；规则和输出格式不变 |
| `smoke_test_v2_1.sh` | 现有数据上的测试 A / B / C，见下文 |
| `README_v2_1_ZH.md` | 本文件 |

`export_trainer_inputs_v2.py`、训练器、`train_q_heads_v2.sh`、`median_seed_v2.py`、`dec_override_calibration_v2.py` 都**原样复用**。v2.1 的 q 行文件 schema 仍是 `nav3r-redo-qrows/v2`，另加 `schema_minor='v2.1'`；meta 多出 `source` 和 `content_path` 两个字段。

## 规则

**每个来源内部**，规则与 v2 逐字相同：

- 只认完整记录；
- 同一 identity 在多个目录完整时，取 launch 最早的那份，并报告重复；
- 每个决策恰有一个 head 文件和一条教师行；
- 逐行交叉校验、G0′ 和负对照都照旧；
- 场景不在 S2 中就失败；
- 来源的 `package_config.json` 中，code_root 必须等于 G0′ 的代码根。

**跨来源**（新增）：

- 同一 identity 在两个来源中都有完整记录 → **硬错误**。
- 同一 identity 出现在两个**不同**的 selection 文件中 → **硬错误**。
- 共用同一个 selection 文件只在冒烟替身时出现，这种情况允许。

**行纳入**：默认改为 `--require-teacher`，即教师为 null 的决策不入行，与 v1 相同。这是协调者 2026-10-07 的决定。`--include-teacher-null` 可以恢复 v2 的默认。

**生产写出条件**：每个来源的 selection 都全部完整才会写出，否则需要 `--allow-missing`。报告里有：

- 各来源的计数、重复、被忽略的部分输出；
- 在并集上计算的门槛量（行数、决策序号 ≥ 4 的行数、教师物体比例）。

这些门槛量只作描述，门槛本身不变。

## 生产运行顺序（两次采集都完成并各自通过 validate 之后）

```bash
$PY pack_q_rows_v2_1.py --out qrows/qrows_v2_1.pt
$PY relabel_strict_v2_1.py qrows/qrows_v2_1.pt strict_labels
$PY export_trainer_inputs_v2.py qrows/qrows_v2_1.pt trainer_inputs
GPU=5 bash train_q_heads_v2.sh
$PY median_seed_v2.py runs_strict strict_median_runs_v2
mkdir -p dec_override && $PY dec_override_calibration_v2.py dec_override/dec_override_calibration_v2.json
```

`$PY` 和环境变量同 v2 README。

## 存储规则（用户 2026-10-07）

- **有真实重建成本的中间产物要保留。**
  - q 行文件约 1.0–1.4 GB（v2.1 行数更多）。它依赖采集缓存，而 head 缓存可能被删除，所以**保留**。
  - 严格标签、所有 run、中位数和 θ_D 结果也都保留。
- **重建便宜的中间产物，训练完可以删。**
  - `trainer_inputs/`（约 1 分钟可由 q 行文件重建）在训练、中位数选择和 θ_D 完成后可以删除；
  - 删除前，`export_report.json` 里的 sha 要和 run 的 `launch_v2.json` 一并保留，以便复核重建结果。
- 冒烟产物中的大文件（q 行文件和 trainer_inputs 的 `.pt`）测试后已删除，只保留日志和 json。
