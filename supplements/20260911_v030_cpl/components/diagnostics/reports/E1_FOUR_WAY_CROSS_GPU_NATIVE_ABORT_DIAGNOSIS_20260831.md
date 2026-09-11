# E1 四路交叉 GPU 并发烟测原生层中止诊断

日期：2026-08-31  
性质：资源/运行时诊断，不是 E1 方法效果结果

## 1. 结论

四路 `unique-render` 调度仍不安全。虽然每个 Habitat renderer 分配到了不同的物理 GPU，但同一张物理 GPU 同时又被另一路任务当作模型 worker，形成如下闭环交叉占用：

- `worker5 -> render4`
- `worker6 -> render5`
- `worker7 -> render6`
- `worker4 -> render7`

四条固定烟测轨迹中，index 0 和 index 2 正常完成；index 1 和 index 3 在原生层以 `SIGABRT (core dumped)` 退出。没有 Python traceback、CUDA OOM、系统内存耗尽或 `/dev/shm` 耗尽证据。因此该目录不能用于 E1 效果统计，只能证明“四路交叉使用模型卡与渲染卡”不满足本机的稳定运行边界。

## 2. 原始证据

远程失败目录：

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/
physbench_nav3r_objectnav_20260814/runtime/publication/
icra2027_v011_new_experiments_20260831/results/
e1_no_v183_concurrency_smoke_unique_render_r1
```

控制器日志：同级目录
`e1_no_v183_concurrency_smoke_unique_render_r1.controller.log`。

最终事实：

| selection index | worker/render | 结果 | 最后可见进度 |
|---:|---|---|---:|
| 0 | 5/4 | 正常落盘 | 约 200 步后结束 |
| 1 | 6/5 | `SIGABRT/core dumped` | 50 步 |
| 2 | 7/6 | 正常落盘 | 500 步 |
| 3 | 4/7 | `SIGABRT/core dumped` | 50 步 |

控制器明确记录 PID 3478973 与 3478980 为 `Aborted (core dumped)`。两个失败日志都没有解释性 Python 异常，所以不得把它们改记为导航失败轨迹。

主机资源检查同时显示：

- 物理内存总量约 2.0 TiB，可用约 1.6 TiB；
- `/dev/shm` 可用约 860 GiB；
- 日志中没有 `CUDA out of memory`；
- 也没有 `no quality-gated point cache`、`Traceback` 或明确的数据/模型错误。

## 3. 与前一次八路失败的关系

前一次 E1/E2 同时运行共八路，所有 Habitat 上下文集中共享 GPU7 renderer，表现为重建缓存未能在首个导航决策前建立。此次把 renderer 分散到 GPU4--7 后，点云链路可以正常工作并完成两条轨迹，但交叉 worker/renderer 的四路并发仍触发原生层中止。

两次失败共同指向资源拓扑，而不是 E1 的关闭 arbiter 变量：

1. 单路 split-device 的 E1/E2 smoke 均已经通过；
2. 两路完全物理隔离的后续烟测也通过；
3. 模型、数据、selection、导航参数与分析门槛均未改变。

## 4. 修复与接纳规则

修复只改变资源调度：并发数降为 2，使用两个完全不重叠的物理 GPU 对：

- `worker5 -> render4`
- `worker7 -> render6`

正式 66 条仍使用原四个固定分片，分两波运行；不改变任何实验变量、权重、阈值、指标或统计方法。对应预注册修订为：

```text
configs/preregistration_e1_e2_disjoint_pair_scheduling_amendment_20260831.json
```

替代 launcher 为：

```text
code/run_e1_e2_single_variable_disjoint_pairs_h100.sh
```

两路隔离烟测随后以 2/2 记录、2/2 视频、链路审计通过完成，ZPlusM 总接受率为 197/220（89.55%）。只有在这项门槛通过后才启动 E1 正式 66 条。

## 5. 论文与交付约束

- 该失败不进入方法效果表；
- 失败目录、控制器日志和修订预注册全部保留；
- 不删除失败轨迹，也不把原生层中止当作 SR=0；
- 论文只引用后续完整通过身份、链路、视频与原始记录门槛的正式结果。
