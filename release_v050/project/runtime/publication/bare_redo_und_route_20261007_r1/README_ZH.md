# 理解侧重做：单次 val 路线采集 + 标注器 v3 + GT 点云 v2（build-und，2026-10-07）

**状态**：只完成了构建和 CPU 测试，**没有启动过任何采集或 habitat 作业**。冒烟测试和正式运行由 lead 负责。

**依据**：
- `reports/redo_20261007/recipes/recipe_und.md`：R1–R3
- `PLAN_REDO_ZH.md`：第 4 节
- `reports/bug_audit_20261006/findings/findings_understanding.md`：F1–F7

## 1. 设计

### R1：单次路线采集

**回合**：与 E7 相同的 180 个 val 回合。
- 顺序是 val-36（按 `selection36` 的顺序）在前，E7X-144（按 `selection144` 的顺序）在后。
- 每 4 个回合一块，共 45 块，不打乱。
- `selection180.json` 由 `make_selection180_v1.py` 生成。生成时做了以下核对，没有读取任何结果：
  - 每个 `episode_index` 对应的 `episode_id` 和类别与官方 val content 一致；
  - `identity_sha256` 与 runner 的 `episode_identity(split=val)` 公式重算结果一致；
  - 每个条目与 E1 的 `selection983` 中同 identity 的条目逐字段相同；
  - val-36 每个场景 1 个回合，E7X 每个场景 4 个回合，覆盖同样的 36 个场景。

**策略**：bare 驱动，用写入关闭的 `nav3r_zplusm_mtu3d` 路径，每个决策都断言 logits 与 bare MTU3D 相同（这部分照搬 redo worker）。

**协议**：
- depthspin：深度用默认裁剪平面；每次决策前转 12×30°；navmesh 按 r0.17/h1.41 重新烘焙，36 个场景的指纹都要核对。
- BFIX 取 a+b，确认规则取 C0。
- 记忆配置与部署一致：LRU、percentile 5、超上限时 uniform、aspect。
- 不录视频。

**runner**：`und_runner_entry_v1.py`，即 redo runner 的原样拷贝，再追加以下内容：
- **U-ROW**：每次自然决策之后，写一行 v2 long-history 记录，复用固定 sha 的 v2 `long_history_support.write_row`。这对应 E7 driver 的第 3 处改动，调用语句一字不差。
- **U-SMOKE**：E7 的第 5 处改动，允许 64 步的工程冒烟。
- **守卫**，任何一条不满足就直接失败：`split=val`、`policy=nav3r_zplusm_mtu3d`、不设 `NAV3R_TEACHER_PATH`（即 TEACH 关闭）、C0、不带 `--capture-training-root`。
- E7 的第 1、2、4 处改动不需要，因为这条路径不经过 capture-training-root。

**worker**：`und_capture_worker_entry_v1.py`，即 redo worker 的原样拷贝（含 inflow 和精简的身份头缓存），再追加：
- **U-TX：快照/回滚事务日志**，对应 `update_point_branch` 中拍快照到回滚的那段代码。
  - 拍快照时记下 inflow 缓冲区的长度。
  - 回滚时，把这之后的合并从缓冲区移出。这样 inflow 里只剩已提交的合并，与部署时的地图一致，M0 回放可以精确复现。
  - 每个 `inflow_*.npz` 旁边写一个 `inflowtx_*.npz`，内容是事务日志，以及被回滚的合并的原始输入，供其他记忆策略的回放自行判断。
  - 旧的 inflow 记录器正是在这里丢了 2/180 个回合。
- **U-PAIR**：每个决策写一条同状态记录，语义与 E7 的 `build_pair` 一致，包括：
  - 执行 logits 与原始 bare logits 完全相等；
  - 候选拓扑的 sha；
  - head 缓存、inflow 和 tx 文件的路径与 sha。
- **U-VIEW**：每个请求里的每一帧都存到 `observed_frames/<id>/<key>.npz`。
  - key 沿用 v2 的定义：`sha256(pose + depth)`。
  - 每出现一个新帧，就在 `observed_frames_manifest/<id>.jsonl` 里加一行，记录序号、key、文件 sha、位姿、位置和请求类型。
- **U-SUP**：每个决策导出以下内容到 `semantic_support/<id>_<dec>.npz`，不再保存 `_rgbd.npz` 副本：
  - MTU3D 合并后的点云、候选 mask、候选框；
  - 当时已见帧数、当前帧 key、本次决策输入帧的 key、决策位置。

  同时写一行 `und_audit`（schema `nav3r-und-route-audit/v1`）。
- E7 原来的审计 schema 不再沿用，由 redo 的 `nav3r-global-cloud-capture-audit/v1` 加上 `und_audit` 取代。

**调度器**：`run_und_capture_v1.py`，在 `run_redo_capture_v1` 的基础上改写。
- GPU 预算按其他用户最近的峰值计算；OOM 时只把缺失的回合重新排队。
- 每块的流程：导航 → 同一张卡上跑 `label_v3` → `gt_cloud_v2` → CPU 校验。
- 仅正式运行时，校验通过后再执行清理：删除 `observed_frames/`（保留 manifest）；删除非时段状态的 support，并保留其 sha 清单。

### R2：标注器 v3（`label_v3.py`）

**复用**：v2 的 `evaluate_long_history` 按路径加载，并核对 sha，与 E7X 固定的版本相同。复用的函数有 `target_ids`、`render_pose`、`point_labels`、`score_candidates`，以及 `select_rows`。

**改动只有两处**：
1. 深度用 habitat-sim 的默认值（near 0.01，far 1000），并且回读实际传感器的参数，不是默认值就直接失败。语义传感器不变。这一处修复了看穿墙的 bug。
2. 帧来自 manifest 的前缀，逐帧核对文件 sha 并重算 key。不再依赖 `_rgbd.npz`。

**保留的规则**：
- 1 mm 检查：渲染深度与记录深度在 ≥ 99.9% 的像素上相差不超过 1 mm；点与射线匹配误差 ≤ 1 mm。
- 时段规则：每 50 个动作一个时段，取时段内第一个自然决策。
- "已观察到目标"：截至当时看到过的任意一帧中，某个目标实例 ≥ 231 px。
- 候选判正：支撑点 ≥ 50，且单个目标实例占比 > 50%。

**新增的输出**（仅用于报告）：
- 每个候选的目标占比：单实例占比和任意实例占比，并按三种口径给出判正结果（单实例 > 0.5、任意实例 ≥ 0.5、任意实例 ≥ 0.6）。
- "只看 MTU3D 输入帧"口径下的"已观察到目标"。
- 回读到的深度裁剪平面。

### R3：GT 点云 v2（`gt_cloud_v2.py`）

**回放**：用本次运行自己的记录。
- 回放内容包括初始扫描的 12 次转身，以及每次决策前的 12 次转身。
- agent、动作和传感器几何与 runner 的 `make_simulator` 一致。navmesh 重新烘焙，并核对 `expected_fp_val36.json` 中的指纹。
- `--sim-mode single`（默认）：只用一个语义仿真器，它的观测直接作为 GT 帧。
- `--sim-mode dual`：用两个仿真器，并做深度交叉检查。**未验证**：同一进程能否运行两个 habitat 实例。

**逐步断言**：
- `step` 连续；
- DTG 与记录一致（容差 1e-3 m）；
- 位移与记录一致（容差 1e-3 m），碰撞标志一致；
- 每个决策时刻的位置与 worker 记录一致（容差 1e-4）；
- manifest 中每一帧的位姿都能在回放轨迹上找到（容差 1e-4）；
- 初始 DTG、最终 DTG 和路径长度与记录一致。

**点云生成**：
- 距离范围取 (0.03, 12) m。**这是一个待 lead 拍板的决定**；v1 实际用的是 (0.52, 4.98) m。
- 步长 4。
- 用 3 cm 体素做精确去重（v1 用的是 xor 哈希）。
- **只为时段状态写文件**。字段 `xyz_rel_fp16` 等与 v1 相同，下游 R4 可以直接读取。

## 2. 文件（sha256 取自 setup 后的最终版本）

| 文件 | sha256 | 作用 |
|---|---|---|
| `und_runner_entry_v1.py` | fb52a4ec… | runner：redo 原样拷贝 + U-ROW / U-SMOKE / 守卫 |
| `und_capture_worker_entry_v1.py` | e459ba0b… | worker：redo 原样拷贝 + U-TX / U-PAIR / U-VIEW / U-SUP + dry-run |
| `und_support.py` | 08b5eaaf… | 导出、事务日志、manifest、按路径加载 v2 |
| `label_v3.py` | ac0c1a17… | 标注器 v3 |
| `gt_cloud_v2.py` | 640a840a… | GT 点云 v2 |
| `run_und_capture_v1.py` | 17fd845c… | 调度器（setup / plan / smoke / schedule / shard / post / audit） |
| `make_selection180_v1.py` | 1f351cbc… | 生成选集（已运行） |
| `selection180.json` | d99dc34f…（canonical 29877c99…） | 180 个回合 |
| `expected_fp_val36.json` | bacfdeec… | 36 个 val 场景的 navmesh 指纹，拷自 navfix 包 |
| `arms_und_route.json` | 06034c2e… | arm 规格 |
| `writeoff_control.py` | acd89314… | 与 redo 包字节相同 |
| `package_config.json` | 80737cd4… | setup 生成，固定所有代码、v2 模块和语义配置的 sha |
| `test_und_cpu_v1.py` | dd92e84f… | CPU 测试 |
| `tests_out/` | — | dry-run 补丁文本和 `test_report.json` |

上表只列出前缀，完整 sha 见 `package_config.json` 的 `code_sha256`。

## 3. 与 E7 / E7X 的差异及原因

| 项目 | E7 / E7X | 本包 | 原因 |
|---|---|---|---|
| 协议 | 旧协议（深度 0.5/5、无逐决策旋转、自带 navmesh） | depthspin、重新烘焙 navmesh、BFIX a+b、C0 | 三个旧协议 bug |
| 执行路径 | `mtu3d_baseline` 加 E2 v26 缓存（每决策 22 MiB `local_memory`） | 写入关闭的 nav3r 路径：inflow、精简 head 缓存，逐决策断言等同 bare | 一次采集即可得到 inflow 和 head 缓存，F4/F5 在结构上消失 |
| 点云 | 第二次采集（S1b），用旧预处理 | 同一次运行的 inflow，部署时的记忆配置 | F1：R4 改用部署预处理 |
| 回滚 | 合并已回滚但仍留在 inflow 中 | 只保留已提交的合并，回滚记录写进 sidecar | M0 回放可精确复现 |
| 观察帧 | 每行记录带全部路径；多存一份 `_rgbd.npz` | manifest 加 `observed_frame_count`；标注后删除帧 | 存储 |
| 标注器 | v2 的 `make()`：depth near 0.5、far 5 | v3：默认裁剪平面并回读 | 看穿墙 bug；新协议下深度超过 5 m |
| GT 点云 | 回放 E1、不重新烘焙、z 取 [0.5,5] | 回放本次运行、重新烘焙并核对指纹、逐步断言、(0.03,12) m | recipe 新发现的问题 2 |
| `depth_range_m` | 硬编码为 [0.5,5] | 记录 [0.01,1000]，GT v2 断言这一值 | recipe 新发现的问题 1 |
| teacher | 不写 | 不写（同时有守卫断言） | — |

## 4. 预注册草案（需由 lead 和用户确认后冻结）

**主终点**：
- 只用 E7X-144 回合中、"已观察到目标"（v3 口径）的时段状态。
- 比较 idhead+P1[M5t09] 与 idhead 的对齐 OSG，按状态配对取差值。
- 组件全部来自新的训练侧：身份头、θ_D、P1、M5t09、预处理。
- 读出规则沿用 aligned v2：F3Head + θ_D + q 门槛 + q > P_raw + 规则 D 未触发。q 门槛的数值由训练侧确定。
- 统计：以场景为簇的 bootstrap（10000 次，种子固定）给出 95% CI，再做场景层面的符号翻转检验。
- 判定：CI 下界 > 0 才算正结果。

**纯度主规则**：对称的"单实例占比 > 50%"。MTU3D 候选要求支撑点 ≥ 50；P1 proposal 用同一定义。

**敏感性分析**（一律报告，不用于选择）：
- 旧的非对称口径：proposal 任意实例 ≥ 0.5；
- 任意实例 ≥ 0.6；
- 只把 MTU3D 输入帧算作"已观察"。

**次要终点**：
- 180 个回合合并后的同一对比（含 val-36；val-36 曾用于早期选择，需注明）；
- M5t09 − M0；
- idhead 与原始 MTU3D 的对比；
- Q2：与使用相同组件的新闭环关联。

**排除规则**（只按技术原因，全部报告数量）：
- 最多重试 3 次（仅限 OOM）后仍没有完整记录的回合；
- 标注器 1 mm 对齐失败的回合，整回合排除；
- GT 回放断言失败的回合，只从 proposal 纯度分析中排除；
- P1 回放 M0 sha 不一致的状态（预期为 0）。
- 不再使用 1e-3 logit 过滤（F5）。不按任何结果排除。

**读出前的验收门**：
- 逐决策审计不变量全部为真；
- 36/36 指纹一致，深度裁剪平面为默认值；
- 每一帧都通过 1 mm 检查；
- GT 回放断言全部通过；
- tx sidecar 与 inflow 一致，M0 回放在 100% 的决策上复现 `map_sha256`；
- R5 状态匹配断言通过：候选数相等、argmax 相等、logits 最大差 ≤ 1e-4（阈值待定）；
- 完整回合 ≥ 175/180，否则先诊断再读出。

## 5. 存储与成本（估计）

**存储**：
- 永久保留约 7 GB：
  - inflow + head 缓存约 20 MB/回合，共约 3.6 GB，参考正在运行的 train 采集；
  - 时段状态的 support 约 2–3 GB；
  - 记录和配对行约 0.5 GB；
  - manifest 和标注结果约 0.1 GB。
- 临时：
  - 观察帧约 0.8 MB/帧、约 450 帧/回合，每块约 1.5–2 GB，标注后即删；
  - GT 点云约 4–8 GB，R4 存好直方图后删除。
- 峰值约 +25–35 GB。

**成本**：
- 导航约 8–11 分钟/回合。正在运行的 train 采集为 480 s/回合；E7X 为 646 s/回合。
- 标注约 0.5–1 分钟/回合，GT 点云约 1–2 分钟/回合。
- 合计约 30–40 job-h。
- 墙钟：12 个并发时约 3–3.5 小时。GPU 4/6/7 目前被 train 采集占用（各约 57 GB），实际取决于预算。

## 6. 测试（只用 CPU，结果在 `tests_out/test_report.json`）

**全部通过**：
- 两个 entry 都是 redo 的原样拷贝，只有新增行：runner 57 行，worker 104 行；worker 唯一改动的原有行是 exec 那一行注入 `und_support`。
- runner dry-run：与 redo 的 dry-run 输出相比，只多了 8 行，删掉的只有被替换的 `max_steps` 那 1 行。
- worker dry-run：与 redo entry 自己打完补丁后的文本相比，只多了 39 行。AST 结构检查确认：
  - 快照在旧数组保存之前；
  - 回滚是 except 块的第一条语句；
  - sidecar 在 inflow 清空之前写出；
  - pair 在 head 缓存之后构建。
- 事务模拟：在真实的打补丁后的 `CumulativeZPlusM._merge` 上运行（LRU，小上限）。
  - 12 个决策文件中有 5 次"合并后回滚"；
  - 只回放已提交合并时，12/12 个 sha 一致；
  - 按旧记录器的行为回放，0/12 一致。
- 帧 manifest 和 support 导出：v2 key 一致；以下三种错误都被拒绝：过期的 pair、候选顺序不符、重复写文件。
- `build_pair`：用 CPU torch 测试，非有限值写成 null，"执行 logits ≠ 原始 logits"能被检出。
- v2 点匹配：用 MTU3D 自己的投影（从固定 sha 的 `data_utils` 中提取）生成 4000 个点，其中 2327 个点深度超过 5 m；全部标签正确，最大误差 1.6e-6 m。
- 在 E7X chunk00 上：
  - 时段规则复现了 22 个状态；
  - 纯度辅助函数复现了全部 8 个已判正的候选。
- GT 点云：
  - 在 4 个 depthspin 记录上生成回放计划；
  - 针孔反投影与 habitat 的投影互逆；
  - 距离范围过滤和精确去重正确；
  - 3 个复制过来的 runner 函数与 runner 的 AST 相同。
- 调度器：`config()` 和 `verify_pins()` 正常；共 45 块；环境变量中没有 `TEACHER`。
- 没有向 v2 目录、staging 代码根或 redo 包写任何文件。

## 7. 运行方法（留给 lead，尚未执行）

```bash
K=$R/publication/bare_redo_und_route_20261007_r1; PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd $K
$PY run_und_capture_v1.py smoke --arm und_route --gpu 6 --indices 0 --kind smoke64     # 64 步，含 label 和 GT，帧不删除
$PY run_und_capture_v1.py smoke --arm und_route --gpu 6 --indices 36 --kind formal     # 一个完整 500 步的回合
(setsid nohup $PY run_und_capture_v1.py schedule --arms und_route > scheduler.log 2>&1 < /dev/null &)
```

- 默认并发上限为 4,0,4,4。如需修改，编辑 `package_config.json` 里的 `max_point_jobs_per_gpu`；调度器每轮都会重新读取这个文件。
- 冒烟结果写在 `smoke_runs/` 下，不计入任何终点。冒烟运行从不删除观察帧（清理只发生在 `runs/` 下的正式块）；检查完后由 lead 手动删除。

## 8. 待定与未验证事项

**未验证**：
- 端到端尚未在 GPU 上跑过：
  - `model.representation_manager` 在 nav3r 路径下的导出；
  - 注入 exec 全局的 `und_support`；
  - 64 步冒烟与逐决策旋转的配合。
- habitat-sim 相关：
  - single 模式下，带语义数据集配置的仿真器重新烘焙后，navmesh 指纹是否与 runner 一致（不一致会直接报错，届时改用 dual）；
  - dual 模式下同一进程能否运行两个仿真器。
- 标注器与 GT 渲染在真实数据上 1 mm 检查能否通过（新协议下深度超过 5 m）。

**待 lead 决定**：
1. GT 点云的距离范围：(0.03, 12) m 还是全量程。
2. DTG 容差：严格的 1e-3，还是计划中写的 0.05。
3. 观察帧是否保留 RGB（只影响临时存储）。
4. 纯度主规则、"已观察"的口径、R5 中 logits 一致性的阈值。
5. 类别名不做映射。
6. 旧数据约 262 GiB 是否删除。
7. GT 点云坐标沿用 fp16 相对坐标（相对回合起点；与 v1 兼容）。量化误差：坐标绝对值 < 16 m 时 ≤ 0.004 m，16–32 m 时 ≤ 0.008 m。
