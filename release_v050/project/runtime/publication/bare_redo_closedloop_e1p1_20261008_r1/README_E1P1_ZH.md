# E1 + P1 闭环包（build-loop，2026-10-08）

**包**：`publication/bare_redo_closedloop_e1p1_20261008_r1/`。

**依据**：用户 2026-10-08 决定，主要导航对比改为"E1 + P1"对"E1"。设计和分析口径见 `PREREG_E1P1_ADDENDUM_DRAFT_ZH.md`。

**状态**：
- 已用 PRODUCTION 组件完成 setup（θ_q 0.6、persist 2，来自 `theta_q_e1p1.json`）；
- dry-run 25/25 通过；
- 冒烟测试的结果见 `tests/`。
- **正式运行未启动。** 启动前需要两件事：
  - 负责人确认预注册补遗，并定稿为 `PREREG_E1P1_ADDENDUM_ZH.md`；
  - 再运行一次 `setup --replace`。

**对主闭环**：主闭环 `bare_redo_closedloop_20261007_r1` 只读：本包不写入它，不删除它的 STOP_REQUEST，也不启动它的调度器。

## 文件

| 文件 | 作用 |
|---|---|
| `components_e1p1_v1.py` | 组件加载与校验，是 `components_v1_1.py` 的最小变体，复用其 helper，null 来源一律报错。还会核对 `theta_q_e1p1.json` 的 provenance（verifier / calibration sha、Platt、`p1_proposals` sha、C0、rule D 关闭、前 16、persist 半径），并要求确认规则等于主闭环 `components.json` 中的规则 |
| `components_e1p1.json` | PRODUCTION 组件 |
| `components_e1p1_PLACEHOLDER.json` | 测试用占位（θ_q 0.9、persist 1） |
| `components_e1p1_TEMPLATE.json` | 模板 |
| `e1p1_worker_entry_v1.py` | 由 `p1_worker_entry_redo_v1.py` 去掉身份头得到。没有 F3 / F4 / 规则 D；P1 插入与 p3mh 相同；包含 M5t09；persist 可配置 |
| `run_redo_closedloop_e1p1_v1.py` | 调度器（单 arm），与主闭环共享显存记账 |
| `redo_closedloop_validate_e1p1_v1.py` | 校验器，带 `--main-e1` 选项，用主闭环自己的校验器校验 E1 对照组 |
| `redo_closedloop_compare_e1p1_v1.py` | 分析脚本。主要对比是 e1p1 − E1；head_q_dec / p3mh 只作背景 |
| `tests/` | `test_dryrun_e1p1_v1.py`、`setup_e1p1_v1.sh` 以及结果文件 |

**逐字节拷贝**（均来自主闭环，`setup` 时与固定的 sha 比对）：
- `redo_runner_entry_v1.py`
- `p1_proposals.py`
- `mh_policy_patch.py`
- `writeoff_control.py`
- `selection1000.json`
- `navfix_expected_fp.json`
- `depthspin_validate_v1.py`
- `components_v1_1.py`

## 正式运行流程

```bash
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_e1p1_20261008_r1; cd $X; export PYTHONDONTWRITEBYTECODE=1
DRV=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python; WRK=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
cp PREREG_E1P1_ADDENDUM_DRAFT_ZH.md PREREG_E1P1_ADDENDUM_ZH.md        # 定稿
$DRV run_redo_closedloop_e1p1_v1.py setup --components components_e1p1.json --caps 10,0,10,10 --replace
CUDA_VISIBLE_DEVICES= $WRK tests/test_dryrun_e1p1_v1.py --json tests/dryrun_result_e1p1_production.json
# 负责人先写好 scheduler_status.json 的 other_hist 种子，再启动：
(setsid nohup $DRV run_redo_closedloop_e1p1_v1.py schedule > scheduler.log 2>&1 < /dev/null &)
$DRV redo_closedloop_validate_e1p1_v1.py --main-e1 --json analysis/validate_final.json     # 需要主闭环的 E1 已到 1000 条
$DRV redo_closedloop_compare_e1p1_v1.py analysis/final.json analysis/final.md --validation analysis/validate_final.json
```

## 共享显存记账

做法与 `run_redo_capture_sup_v1.py` 相同：
- 命令行里包含两个包中任一路径的进程都算作"本方"；
- 主闭环中仍在运行的 shard（没有 `completion.json`，且 launch 记录的 pid 还活着）按主闭环 `package_config` 中的 job_mib 计入预算。这个配置每轮循环只读一次。

**注意**：主闭环的 v1_1 调度器只把它自己的进程算作本方，所以 e1p1 的进程在它看来属于"其他用户"。这样不会导致 OOM，但它打包得会更保守。

## 成本与存储

- 约 135 job-h（参照 depthspin 重跑 p3mh 的 487 s/回合），**UNVERIFIED**。
- 记录约 1.5 GB，永久保留；不写视频，不写缓存。
