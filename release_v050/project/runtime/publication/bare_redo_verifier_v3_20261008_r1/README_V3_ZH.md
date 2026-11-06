# bare_redo_verifier_v3_20261008_r1（build-ver3）

P1 verifier v3：只用 train 构建和评估。协议见 `PREREG_VERIFIER_V3_ZH.md`（sha 在 `sha256_prereg_v3.txt`），冻结后的变更见 `ADDENDUM_1_ZH.md`。结果在 `runs/crossfit_v1/results.json`（预注册门判定为 **FAIL**），post-hoc 描述性分析在 `runs/crossfit_v1/posthoc_gap_POSTHOC.json`。

## 文件

| 文件 | 作用 |
|---|---|
| `v3_extras.py` | 每个决策、每个簇的附加原始字段（S1 七类分布、形状/shell、地图观测、MTU3D 候选、GT 实例构成） |
| `v3_stream_rows.py` / `run_v3_rows.sh` | 行流 = `p1_stream_rows_v2_1` + 附加字段（GPU 5）。输出 `runs/rows_v3`，`p1v2_1_rows.load_rows` 可读 |
| `v3_common.py` | fold、80 维特征、E1+P1 反事实引擎（与 `p1_theta_q_e1p1_v1` 一致，I1 已验证）、选格规则、bootstrap |
| `v3_identity_check.py` | I1：在官方行上复现 `theta_q_e1p1.json` 的 528 个计数，结果 `runs/identity_I1.json` |
| `v3_rows_check.py` | I2：新行的覆盖与一致性检查 |
| `v3_crossfit.py` / `run_v3_crossfit.sh` | 交叉拟合 B0 / V3G / 次要臂 / 消融，plain 与 nested 反事实、门、最终 V3G 重拟合。输出 `runs/crossfit_v1/` |
| `v3_tables.py` | 从 `results.json` 生成表格 |
| `v3_posthoc_gap.py` | post-hoc 描述性分析（结果后写成，不参与选择） |

## 主要输出（`runs/crossfit_v1/`）

| 文件 | 内容 |
|---|---|
| `results.json` | 全部指标、门判定、来源 |
| `oof_q.npz` | 各臂每个簇的 OOF q |
| `folds.json` | fold 划分 |
| `final/verifier_v3_final.pkl` | 5 个 HGB 成员、特征名/分组、θ/persist、Platt |
| `final/theta_v3.json` | 最终 θ 与 persist |

## 在新采集（build-pts2）上重跑

```
RUN_GLOB='<新采集>/runs/cap_train_chunk*' GT=<新 GT 云> BB=<新 S1 backbone> HEAD=<新 S1 head> \
  COMMON=<含 p1v2_common / p1v2_1_rows / p1_stream_rows_v2_1 的目录> ROWS=<新行目录> ./run_v3_rows.sh
ROWS=<新行目录> OUT=<新输出目录> ./run_v3_crossfit.sh   # 默认等待 logs/<行目录名>.exit
```

注意：
- 新采集的 inflow 格式（update_steps / update_poses / points / confidence / query_locs_mtu3d 等）需保持不变；
- MapState / apply_inflow 来自 COMMON 目录；
- bare 结果与 P_raw 标定默认读 redo 的文件，新协议下要用 `--outcomes` / `--calibration` 指定新的；
- `run_v3_crossfit.sh` 目前不传这两个参数，需要时直接调用 `v3_crossfit.py`。
