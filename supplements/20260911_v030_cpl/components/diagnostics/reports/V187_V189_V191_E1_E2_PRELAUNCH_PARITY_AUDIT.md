# V187/V189/V191 与 E1/E2 启动前对齐审查

结论：静态实现支持两个干净的单变量消融。远程运行代码与本地发布快照的 7 个关键文件 SHA256 完全一致；E1 必须特别保留 V152 shared-counterfactual audit，不能沿用旧 launcher 中 `active` 同时控制两个机制的写法。

| 项目 | v187 correct | E1 no-v183 | E2 every-observation | 审查 |
|---|---|---|---|---|
| selection | v187 identity-fresh66 | 完全相同 | 完全相同 | 通过，文件 SHA `54e2...db20b` |
| v182 adapter | seed123，SHA `39650e...437b` | 完全相同 | 完全相同 | 通过 |
| shared task adapter | SHA `ff3964...fe45` | 完全相同 | 完全相同 | 通过 |
| point control | `none` | `none` | `none` | 通过 |
| V152 same-state audit | 开启 | **仍开启** | 仍开启 | 通过；避免隐含第二变量 |
| v183 arbiter | 开启 | **关闭** | 开启 | E1 唯一方法变化 |
| v183 mechanism report | 固定报告 | **不传** | 固定报告 | worker 对禁用+仍传报告会 fail-closed |
| ZPlusM schedule | `defer_commit_until_translation` | 相同 | **`every_observation`** | E2 唯一方法变化 |
| initial scan | 12 步、无目标信息 | 相同 | 相同 | 通过 |
| episode budget | 500 | 500 | 500 | 通过 |
| STOP threshold | 0.10 m | 相同 | 相同 | 通过 |
| goal coordinate | policy 不读取 | 相同 | 相同 | 通过 |
| worker/runner | 冻结发布代码 | 相同 | 相同 | 关键 SHA 完全一致 |
| comparator | v187 immutable correct | v187 immutable correct | v187 immutable correct | 最小协议允许 |

## 关键代码 SHA 对齐

- `run_objectnav_v26_eval_h100.sh`: `46e9ded9...221e`
- `run_mtu3d_objectnav_ab.py`: `da4298f1...e6cf`
- `mtu3d_objectnav_worker.py`: `9a5ee91d...4e79`
- `objectnav_online.py`: `053d9579...4b94`
- `mtu3d_objectnav.py`: `ec19ad1e...5454`
- `mtu3d_ptv3_active_class_safe_v183.py`: `e0255f40...f011`
- `mtu3d_ptv3_layer34_quality_gate_v182.py`: `19b5a923...5af`

## 动态 smoke 必须验证

1. E1 的每个 decision 不再含 `v183_active_class_safe_audit`，但仍含 V152 same-state audit 和 v182 layer3→4 融合审计。
2. E2 的每个 decision 仍含 v183 审计，且 action schedule 全部标记为 `every_observation`。
3. 两者的 adapter/task SHA、500 步预算、12 步扫描、视频与 chain audit 均通过。
4. smoke 仅检查契约；其结果不得用于改阈值、样本或正式停止规则。
