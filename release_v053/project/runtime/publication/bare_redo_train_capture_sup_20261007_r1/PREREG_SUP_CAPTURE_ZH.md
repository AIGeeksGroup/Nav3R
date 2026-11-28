# 预注册：train 补采 sup145（2026-10-07）

## 授权

用户 2026-10-07 回复"要补采"。背景是：每次决策前加了 12×30° 扫描之后，每个回合的决策数大约减少到原来的 0.77。由此推算，train600 的身份头训练行约为 5,100，置信区间约 4,300–6,200，原来"≥ 5000 行"的门槛有可能达不到。

## 回合（规则写定在先，不读取任何结果或标签）

- 范围：train600 的 145 个场景，每个场景补 1 个官方 HM3D ObjectNav-v2 train 回合，共 145 个。
- 候选池：该场景官方 content 文件（与 train600 是同一个文件）中，identity 不在 train600 里的全部回合。identity 用 runner 的 episode_identity 公式计算。
- 抽取顺序：`random.Random('20261007:' + scene_id)` 打乱候选池，然后依次检查，取第一个通过 runner / preflight 有效性检查的回合。检查都在重新烘焙的 navmesh（r0.17 / h1.41 / climb0.10 / cell0.05）上进行：
  - 起点的水平吸附距离 ≤ 1e-4 m，且起点可行走；
  - 到全部官方视点的测地距离有限；
  - 类别属于 runner 的 6 个类别之一。
- 每个场景的 navmesh 指纹必须等于 `expected_fp_train600.json`。
- 场景与 train600 相同，所以 S2 场景切分（101 / 20 / 24）直接适用：新回合按所属场景归入相应分区。

脚本是 `pick_sup_v1.py`，输出 `selection_sup145.json` 和 `pick_sup_v1_report.json`。

## 协议

与 `bare_redo_train_capture_20261007_r1` 完全相同：
- runner 和 worker 入口原样复制，sha 一致；
- 修正后的深度、每次决策前的扫描、重新烘焙的 navmesh；
- 确认规则 C0，B-a + B-b；
- 不加 M1/M2，v182b 写入关闭；
- 每个决策写 inflow、精简 head 缓存、教师标签。

arm 名为 `cap_sup`，规格与 `cap_train` 字节一致，只改了 description。

调度器 `run_redo_capture_sup_v1.py` 由 `make_sup_package_v1.py` 从主调度器生成，只做了以下替换，每处的替换次数都有断言：
- 文件名和 SHM 目录；
- 与主采集**共享 GPU 记账**：主采集的分片算作"自己的"进程，在途分片按 job_mib 12.5 GB 记账，因此两个调度器不会把对方当成其他用户的峰值。

只有在主采集的 pending 为 0 之后才启动。

## 用途（写定在先）

- **身份头流水线**（打包 → 严格标签 → 训练 → θ_D）使用 train600 + sup145 的全部完整记录。
  - 行数门槛等原有门槛不变，按合并后的数据检验。
  - 分区一律按场景取 S2 分区。
- **确认规则 C 和 M1/M2 的选择**仍然只用 train600，与已冻结的预注册一致；sup145 不参与。
- **P1/S1 和 M5** 仍按各自的预注册使用 train600 / TA，sup145 不参与。

## 有效性与存储

- 与主采集相同：用 `redo_capture_validate_sup_v1.py` 检查，任何不满足都停下诊断，不悄悄剔除。
- 预计约 3–4 GB。不写视频。
