# 补充说明 1：修正评估器的 identity 判定（2026-10-07，此时尚未看到任何变体结果）

## 发现过程

在已完成的 17 个采集回合上做部分 identity 检查（`dev_partial_select.json`）时，有 1 个回合（22a03d77bbec，第 4 个决策）不一致：评估器重算出的 B-a"靠近失败目标"判定为 True，而记录中是 False。

**原因：**
- 到达 frontier 终点（`frontier_terminal_reached`）后，runner 会把 `target_world` 设为 None（`run_mtu3d_objectnav_ab.py` 第 1812 行），然后强制重新决策。
- 因此在下一个决策里，B-a 用来比较的"上一个目标"`_nav3r_prev_target` 是 None，`near` 也就记为 False。
- 评估器原来用的是上一个决策的 target_world。

**影响：**
- B-a 的回退只会发生在"上一个目标是物体且执行失败"的情况下。这时 `target_world` 不可能是 None，因为物体目标不会触发 frontier 终点的处理。
- 所以 runner 的回退行为本身是正确的，这里只是诊断字段 `near` 的语义问题：上一个目标是 frontier 终点时，`near` 恒为 False。

## 修改

评估器 identity 模式中，若决策原因为 `frontier_terminal_reached`，参照目标取 None，与 runner 一致。

- 选择规则、网格、采纳门都不变；反事实路径也不受影响，因为 identity 模式只用这一判定做核对。
- 修改后的 sha 见 `sha256_prereg_confirm_select_v2.txt`。
- 当时 `dev_partial_select.json` 因 identity 失败而中止，没有产生任何变体结果。
