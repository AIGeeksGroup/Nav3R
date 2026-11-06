# 补充说明 3：M1/M2 选择器的 logit 来源（2026-10-07，写于看到全量数据或任何选择结果之前）

## 问题

在部分数据（26 个回合）上做代码测试时，诊断计数显示：有 24 个物体步的 action 记录中，`current_target_logit` 与所属决策的值不一致。

逐条检查后发现，这些全部是 **STOP 步**。原因是 runner 在 STOP 时写的 action 记录（`run_mtu3d_objectnav_ab.py` 约第 1702 行）没有写入该字段，读出来就是 None。

## 影响

- runner 中 M1/M2 门实际读取的是变量 `current_target_logit`，它**只在决策时赋值**（第 1337 行），并一直保持到下一次决策。
- `select_stop_params_v2.py` 原来读的是 action 记录里的字段，这样一来 STOP 步的 logit 全部为空。结果是 M2 表中任何正确 STOP 都不会被"取消"，L_v 会错误地取到网格最大值。

## 修改

新增 `select_stop_params_v2_1.py`：
- logit 一律改用所属决策记录中的 `current_target_logit`，与 runner 门的输入完全相同；
- 另外诊断 action 记录中"字段存在但值不同"的情况（预期为 0），以及字段缺失的步数。

其余规则（补充说明 2）全部不变。

旧版 v2 只在部分数据上用过一次，用途是代码测试，存放在 `dev/` 下；其结果没有被用于任何决定。sha 见 `sha256_prereg_m1m2_v2.txt`。
