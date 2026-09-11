# NEW_EXPERIMENTS_PLAN 执行结果总表

| ID | 状态 | 核心结果/边界 |
|---|---|---|
| E0 | 完成 | fresh320 严格 StopSR@0.25：41.5625%→51.8750%，+10.3125 pp；scene CI `[+4.9689,+15.9699] pp` |
| E1 | 完成 | no-v183：StopSR@0.25 60.6061%→42.4242%，−18.1818 pp |
| E2 | 完成 | clean r2 66/66；map commit 6,796→12,578，二值指标全持平，1/66 action trace 分叉并轻微恶化连续进度；r1 48/66 失败单独保留 |
| E3a | 完成 | 已从 v191 raw logs 提取 episode/worker/round-trip P50/P95；不支持 real-time 主张 |
| E3b | 未运行 | 12×2 paired peak-memory selection、worker 和预注册已冻结；无显存/RSS 结果 |
| E4 | 未运行 | 33 sequences×4 arms 的数据、环境、干预代码和预注册已准备；无性能结果 |
| E5 | 可行性审计完成 | 不可变 runner 只接纳 selected seed123；seed42/777 未启动在线实验 |

本表中的“完成”指具备可解释机器结果，不把代码准备、静态审计或不完整轨迹算作性能实验完成。
