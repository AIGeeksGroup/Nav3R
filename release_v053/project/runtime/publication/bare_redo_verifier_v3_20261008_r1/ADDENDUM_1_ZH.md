# 附录 1：冻结后的变更（build-ver3，2026-10-08，写于结果之后）

**协议、特征、模型、选择规则和门都没有改动。** 正式运行 `runs/crossfit_v1` 使用的 `v3_crossfit.py` / `v3_common.py` 与冻结时的 sha 一致（见 `results.json` 的 provenance）。

## 冻结后新增的文件

| 文件 | 性质 |
|---|---|
| `v3_rows_check.py`（I2） | 冻结后、看结果前写成，只做检查 |
| `run_v3_crossfit.sh` | 冻结后、看结果前写成，只做编排 |
| `v3_tables.py` | 结果后写成，只读，用于出表 |
| `v3_posthoc_gap.py` → `runs/crossfit_v1/posthoc_gap_POSTHOC.json` | 结果后写成的 **post-hoc 描述性**分析，不参与任何选择 |
| `README_V3_ZH.md`、本附录 | 文档 |

## 结果后对编排脚本的修改（不影响已有结果）

1. **`run_v3_rows.sh` 与 `run_v3_crossfit.sh` 加上 `PYTHONDONTWRITEBYTECODE=1`**。
   - 原因：`v3_stream_rows.py` 会 import `bare_redo_p1_20261007_r1/p1_stream_rows_v2_1.py`，Python 因此在该包的 `__pycache__/` 里新建了 `p1_stream_rows_v2_1.cpython-310.pyc`（08:45:59Z 创建）。
   - 该包已有的文件都没有被修改。这个 .pyc 是本任务新建的，已删除。
2. **两个脚本的日志和 exit 文件改为按 ROWS 目录名命名**，便于在新行上重跑。默认 ROWS = rows_v3 时文件名与本次运行相同。

修改后的 sha 以远端文件为准；冻结时的 sha 保留在 `sha256_prereg_v3.txt`。
