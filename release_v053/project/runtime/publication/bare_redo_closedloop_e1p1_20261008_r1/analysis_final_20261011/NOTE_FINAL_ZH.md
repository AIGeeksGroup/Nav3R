# E1+P1 vs E1 正式一次性配对分析（ADDENDUM_2 规定的唯一分析）

- 执行时间：2026-10-11 约 19:10 UTC。停止规则在 2026-10-08 23:50 UTC 触发（n=761），在途分片跑完后 e1p1 共 783 条完整记录；主闭环 E1 固定为 761 条。
- 调用方式：`redo_closedloop_compare_e1p1_v1.py ... --partial`。原因：脚本 final 模式要求 E1 达到 1000 条，而 ADDENDUM_2 规定 E1 不再续跑，分析集为两组都有完整记录的配对回合。主对比和统计方法与预注册一致。
- 校验 `redo_closedloop_validate_e1p1_v1.py --main-e1`：ok=false。唯一的错误是完整性计数不足：e1p1 缺 217 个 selection 回合，E1 缺 239 个，都是停止规则造成的。spin、navmesh、depth、audit、组件 SHA 等其余检查均无错误（见 validate.json / validate.log）。
- 配对数 n=752。
- **PRIMARY**：e1p1 − E1，标准 SR@0.10 = **+3.86 pp，95% CI [+1.64, +6.46]**，场景符号翻转检验 p=0.00198。CI 下界 > 0，按预注册判定为正结果。
- 次要指标：
  - SPL +1.39 [+0.78, +2.14]；
  - StopSR@0.25 +3.99 [+1.75, +6.58]；
  - half0 +1.30 [−0.51, +3.36]（n=384）；
  - half1 +6.52 [+2.75, +11.05]（n=368）。
- 文件：final_paired.json / final_paired.md / compare.log。
