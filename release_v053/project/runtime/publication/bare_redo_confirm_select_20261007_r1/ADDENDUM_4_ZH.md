# 补充说明 4：独立审阅后的两处修正（2026-10-07，写于看到全量数据或任何选择结果之前）

依据：独立审阅（review-redo）报告中的 MINOR-2 和 RISK-4。审阅期间刻意没有打印任何变体结果。

## 1. 选择和采纳一律用未四舍五入的数值（MINOR-2）

**问题**：在 `cf_confirm_eval_v2_1.py` 和 `select_stop_params_v2_1.py` 中，SR、StopSR、SPL 的均值和 bootstrap CI 先四舍五入到 3 位小数，再用于排序和"CI 下界 > 0"的判断。

- 在 n = 502 时，SR 不会因此出现并列。
- 但 SPL 可能出现人为的并列。
- 此外，下界落在 (0, 5e-4) pp 之间时，会被舍入成 0，从而改变采纳结论。

**修改**：新增两个文件：
- `cf_confirm_eval_v2_2.py`：
  - 均值另存一份未舍入的 `raw`；
  - CI 另存一份未舍入的 `delta_raw`，由 `boot_raw` 计算；
  - 排序和采纳门都只用这些未舍入的值；
  - 显示用的字段仍然舍入。
- `select_stop_params_v2_2.py`：
  - M1 网格的排序用未舍入的 `raw`；
  - 改为导入 `cf_confirm_eval_v2_2`。

规则本身（网格、指标、打平顺序、门槛）一律不变。

## 2. 按采纳规则 C 导出逐回合 bare 结果（RISK-4）

**问题**：P1 的 θ_q 反事实和 M5 的导航代理门都直接读取记录里的 `success_010m`，这是 C0 下的结果。如果阶段 C 采纳了别的变体，凡是被改变的回合，bare 结果都会不同，rescued / broken 的计数也就跟着出错。

**修改**：
- 新增 `export_outcomes_C_v1.py`：用 `cf_confirm_eval_v2_2.replay`，在采纳的规则下精确计算全部 600 个 train600 回合的结果，写入 `bare_outcomes_C.json`；没有被改变的回合，必须与记录完全一致。
- P1（θ_q）和 M5（导航代理门）改为读取这个文件，对应的新版本文件由各自的包提供；并且要断言文件中的规则与 components 中的规则一致。
- 本步骤不做任何选择。

## 运行顺序（采集完成后）

1. `cf_confirm_eval_v2_2.py select confirm_select.json --md confirm_select.md`
2. `export_outcomes_C_v1.py confirm_select.json bare_outcomes_C.json`
3. `select_stop_params_v2_2.py confirm_select.json stop_params.json --md stop_params.md`

v2_1 的各个文件保留不动，只作为历史记录。sha 见 `sha256_prereg_v2_2.txt`。
