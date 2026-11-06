# 补遗 v1_1：独立审查发现的两项修正（2026-10-07）

所有修正都以**新文件**的形式提供，v1 文件一律不改。以下 v1_1 文件取代对应的 v1 文件：

| v1_1 文件 | 取代 |
|---|---|
| `components_v1_1.py` | `components_v1.py` |
| `run_redo_closedloop_v1_1.py` | `run_redo_closedloop_v1.py` |
| `redo_closedloop_validate_v1_1.py` | `redo_closedloop_validate_v1.py` |
| `smoke_driver_v1_1.py` | `smoke_driver_v1.py` |
| `tests/test_dryrun_v1_1.py` | `tests/test_dryrun_v1.py` |
| `components_TEMPLATE_v1_1.json` | `components_TEMPLATE.json` |

新增的测试文件是 `tests/test_components_null_v1_1.py`。

**README 第 4 节的流程改用 v1_1 文件名**：
- `components_v1_1.py check`
- `run_redo_closedloop_v1_1.py setup / schedule`
- `tests/test_dryrun_v1_1.py`
- `smoke_driver_v1_1.py`
- `redo_closedloop_validate_v1_1.py`

**配置的版本绑定**：`package_config.json` 中记录了写入它的调度器（`scheduler`）。v1_1 的 `shard` 和 `schedule` 遇到其他版本写的配置会拒绝运行。

> 注意：v1 调度器本身不检查这一点，所以**不得再用 v1 调度器启动任何运行**。

## MINOR-1：来源值为 null 时曾被静默跳过（`components_v1.py`）

**修正后的规则**：任何 source 的指针解析为 null 都直接报错。只有两条明确的例外：

1. **记忆策略**：M5 的 `adopted_memory_policy` 为 null 时，闭环的记忆策略必须是 M0（LRU 131072），否则报错。
2. **θ_D**：`rule_choice.theta` 为 null 时同样报错，不可加载。关闭规则 D 需要用户批准。

**PRODUCTION 来源按文件名和指针固定**：

| 组件 | 来源文件与指针 | 补充校验 |
|---|---|---|
| 确认规则 | `confirm_select.json` 的 `choice.adopted` | 用 `cf_confirm_eval_v2_2.py`（路径 + sha256，按路径导入，不写字节码）中的 GRID / vname 映射成 {name, prm} |
| stop flags | `stop_params.json` 的 `runner_stop_flags` | producer 必须是 `select_stop_params_v2_2.py`（路径 + sha256）；`stop_params.json` 中的 `confirm_rule` 必须等于闭环使用的规则 |
| θ_D | `dec_override_calibration_v2.json` 的 `rule_choice.theta` | — |
| θ_q | `theta_q.json` 的 `theta_q` | — |
| 记忆策略 | `adopted_memory_policy` | 需与 `mh_eval` 的输出格式完全相等 |

**测试** `tests/test_components_null_v1_1.py`：14 个用例全部符合预期。
- 每一种 null 都报错；
- θ_D 为 null 时报"rule D off"；
- 记忆策略为 null 时，配 M0 通过，配 M5t09 报错；
- 规则映射错误、producer 名字错误、`stop_params` 的规则不一致、来源指针错误，都会报错。

## MINOR-4：校验器信任了记录中的 `recovery_prev_target_near`（`redo_closedloop_validate_v1.py`）

v1_1 改为独立重算这个值：

- **参照目标**：上一个导航决策记录的 `target_world`，按 float32 处理，与 runner 一致。
- **例外**：第一个决策没有参照目标；决策原因为 `frontier_terminal_reached` 时，参照目标为 None（runner 会把 target_world 置为 None，见 `bare_redo_confirm_select_20261007_r1/ADDENDUM_1_ZH.md`）。
- **判定**：near = 参照目标存在，且两者 xz 平面距离 ≤ `rejected_object_radius_m`，距离按 float32 计算。

检查内容：
- 重算出的 near 必须等于记录值；
- 回退标志必须等于"（失败或否决）且 near，或被拒的重选"；
- frontier 选择的记录值必须为 None。

## 冒烟记录

- v1 的冒烟记录已用 v1_1 校验器、在当时的配置下校验，结果见 `tests/smoke_validate_v1_1_on_v1_smoke.json`。校验通过后，这批记录移到 `runs_superseded_v1/` 下保留。
- 之后用 v1_1 重新 setup（旧组件占位版），并重新跑了冒烟。结果见：
  - `tests/smoke_driver_v1_1.json`
  - `tests/smoke_validate_v1_1.json`
  - `tests/smoke_compare_v1_1.md`
