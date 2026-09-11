# E5 其它 v182 训练种子的当前运行器可行性审计

结论：seed42 与 seed777 的 v182 权重和训练报告都真实存在，且训练报告均为 `phase1_ready`；但它们**不能被当前发布的冻结 ObjectNav 运行器直接加载**。因此按补实验计划第 9 节的先决条件，当前不启动 E5 GPU 测试。

## 证据

三种子聚合报告已通过，但预先选择的在线种子是 seed123：

- 聚合报告 SHA256：`1228abe3ad57f7c2b3572aab3224bf0235d763c0aefeb8e67f0e360c85df3620`；
- selected seed：`123`；
- selected adapter SHA256：`39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b`。

其余真实 checkpoint 为：

| seed | adapter SHA256 | training report SHA256 | report 状态 |
|---:|---|---|---|
| 42 | `b5c52fb5ac74665821a9cd9579c5ed0aeb739e0fa061f35a9b5a5a7e9ac28ccc` | `ed66dce65bc97939c1be0c3b58b0229bf6c9e0064d827971df5f86afee02e4ce` | `phase1_ready` |
| 777 | `29e89bdd39c2b6f1bcccaf39c4cd0f14764d006e61fffe0a9aa88dd2be701474` | `2038b0b94745b48baedcdf212ea18ee6873d04c6959603f0fafb298f0af1b857` | `phase1_ready` |

冻结 worker（SHA256 `9a5ee91d3c55d8cab17d83b12d9d69a4e83a40ca004cee4d02573d9bfd8e4e79`）中的 `validate_v182_training_report` 明确要求：运行时 report 的 seed 与 adapter SHA 必须同时等于聚合报告 `predeclared_online_seed_selection` 中的 selected seed/adapter。故 seed42、seed777 会按设计 fail closed，而不是当前 runner 可直接加载的等价替换。

## 处理决定

不为凑足多种子在线结果而修改这一准入规则。修改后将不再满足“当前 runner 直接加载”的原计划条件，也会把预先选定 seed123 的正式闭环证据和事后扩展混在一起。若论文后续必须加入 E5，应另立预注册协议、生成独立 worker/准入报告，并明确其不是原冻结 v187 运行路径。

本审计没有测量 seed42/seed777 的在线性能，也不对其方向作推断。
