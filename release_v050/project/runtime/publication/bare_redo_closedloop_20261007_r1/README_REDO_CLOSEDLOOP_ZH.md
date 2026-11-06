# 重做后的导航闭环包（build-loop，2026-10-07）

**包**：`publication/bare_redo_closedloop_20261007_r1/`。

**依据**：
- `reports/redo_20261007/PLAN_REDO_ZH.md` 第 5 节，以及第 2 节中 F4 一项；
- train 采集包 `bare_redo_train_capture_20261007_r1`（runner 入口、审查补遗）；
- 上一次闭环 `bare_depthspin_rerun_20261006_r1`。

**状态**：代码已构建，dry-run、CPU F4 测试和旧组件冒烟测试的结果见第 5 节。**正式运行尚未启动。** 正式运行需要两样东西：
- 负责人填写的 `components.json`（全部为 train 侧产物）；
- 定稿的 `PREREG_REDO_CLOSEDLOOP_ZH.md`。

## 1. 文件

**本包编写的文件**

| 文件 | 作用 |
|---|---|
| `components_TEMPLATE.json` | `components.json` 的模板。每个组件都要给出路径、sha256，以及来源（train 产物 + 指针） |
| `components_OLDPLACEHOLDER.json` | 旧部署组件，即 depthspin 重跑用的那一套。**只用于测试**，状态标为 PLACEHOLDER，调度器拒绝用它做正式运行 |
| `components_v1.py` | 组件加载与校验：sha、来源逐值比对、P1 常数、确认规则、stop flags、记忆策略、Platt 与 calibration 的一致性；派生 3 个 arm 规格和每个 arm 的溯源表；`check --deep` 在 worker 解释器中打开 torch checkpoint 做检查 |
| `f4_head_patch.py` | F4：对逐字节相同的 `f3_head_infer.py` 打 3 个锚点补丁（各断言唯一）。query 特征取 `.half().float()`，并加 fp32 诊断 |
| `e1_worker_entry_redo_v1.py` | E1 worker。逻辑与 depthspin 的 `e1_worker_entry_navfix.py` 相同，另外断言 stop flags 为空、审计行带 components sha |
| `f3_worker_entry_redo_v1.py` | head_q_dec worker。由 `f3_worker_entry_bare.py` 改写：组件来自规格并逐个核对 sha，使用 F4 版 F3Head，审计行带 F4 信息和 sha |
| `p1_worker_entry_redo_v1.py` | p3mh worker。由 `p1_worker_entry.py` 改写：全部组件核对 sha；断言 Platt、θ_q、τ、minpts、前 16 与规格相同；记忆策略可为 M5t09 或 M0；使用 F4 |
| `run_redo_closedloop_v1.py` | 调度器（由 `run_redo_capture_v1.py` 改写），模式有 `setup`、`smoke`、`schedule`、`shard`、`audit` |
| `redo_closedloop_validate_v1.py` | 校验器：depthspin 的全部检查、溯源、确认规则重算、BFIX、F4、θ 值、计数 |
| `redo_closedloop_compare_v1.py` | 预注册的分析脚本 |
| `smoke_driver_v1.py` | 依次跑冒烟测试，同一时间只跑 1 个 |
| `status_line_v1.py` | 一行状态（只读） |
| `PREREG_REDO_CLOSEDLOOP_DRAFT_ZH.md` | 预注册草案（中文） |
| `tests/` | `test_dryrun_v1.py`、`test_f4_cpu_v1.py`、`setup_placeholder_v1.sh` 及它们的结果 |

**逐字节拷贝**（`setup` 时与来源包和固定的 sha 比对）

| 文件 | 来源包 |
|---|---|
| `redo_runner_entry_v1.py` | 采集包，sha `5ab0be69…` |
| `f3_head_infer.py` | depthspin，sha `352eff5a…` |
| `p1_proposals.py` | depthspin，`0a40ed5f…` |
| `mh_policy_patch.py` | depthspin，`61a0593d…` |
| `writeoff_control.py` | depthspin，`acd89314…` |
| `selection1000.json` | depthspin，`307ec8e4…` |
| `navfix_expected_fp.json` | depthspin，`bacfdeec…` |
| `depthspin_validate_v1.py` | depthspin，`9e6f738e…` |

## 2. 设计要点

- **组件只有一个来源。** 3 个 arm 的规格都由 `components_v1.derive_arms(components.json)` 派生。
  - `setup` 把结果写入 `package_config.json`。
  - 每个 shard 启动前重新加载 `components.json`，核对 sha 和所有组件 sha，再派生一次，必须与配置完全相同。
  - worker 加载任何组件文件之前，还会再核对一次 sha。
- **溯源。**
  - 每条记录的 `nav3r_component_sha256` 写入该 arm 的完整表（约 40 项）：
    - components sha 和状态；
    - 全部运行代码的 sha、组件文件的 sha；
    - 确认规则、stop flags、θ_D、θ_q、Platt、P1 常数、记忆策略、F4。
  - 分析脚本、校验器和预注册的 sha 另存在 `analysis_sha256`，不进入记录的溯源表，这样修改分析代码不会让已有记录失效。
- **确认规则**：3 个 arm 相同，通过 `NAV3R_CONFIRM_RULE` 传入。E1 也使用确认规则和 BFIX，但不加 M1/M2。
- **TEACH 永不启用。** 调度器删除所有父环境中 `NAV3R_*` / `OBJECTNAV_*` 变量并断言教师变量不存在；runner 自身也断言只在 split = train 时写教师标签。
- **GPU**：habitat 只用 4/6/7。GPU 5 的 cap 必须为 0，每轮循环都检查；不在 {4, 6, 7} 中的 GPU 一律不用。
- **预算调度**：与 depthspin v2 和采集调度器相同。只把本包路径下的进程算作本方，OOM 时只重排缺失的回合。
- **存储**：不写视频（null writer，`videos/` 目录为空），交换文件放在 /dev/shm，不写任何缓存或教师标签，不写字节码。

## 3. F4（`.half().float()`）

**原因**：训练器 `f3_head_fusion_train_v1c.py` 把 `mtu3d_query_features` 存为 fp16，喂给头的是 `qfeat.float()`；重做的 head 缓存同样存 fp16。部署端原来直接用原生 fp32。

**补丁锚点**（各出现 1 次）：
1. `qfeat = baseline['mtu3d_query_features'][0].float()...`，改为 `.half().float()`；
2. audit 构造之前插入 fp32 诊断（只记录，不参与控制）；
3. audit 末尾加上 `f4=...`。

**CPU 证据**：`tests/f4_cpu_result_v1.json`。
- 数据：旧 F3 pack 的前 200 行，16,866 个真实候选。在 CPU 上用部署代码根跑冻结的 stage 2，得到原生特征，dtype 为 **fp32**。
- 对照用的 logits：G0 最大 3.9e-4，这是 CPU 与 GPU 之间的差。

| 指标 | 旧部署头（`5438dfc7…`，θ_D −54.21） | 新 head 包冒烟 checkpoint（`b1861ed7…`） |
|---|---|---|
| \|OLD − F4\| 最大值 | **0.0111** | 5.7e-6（冒烟模型几乎没学） |
| \|OLD − F4\| p99 / 中位数 | 0.0106 / 0.0048 | — |
| TRAIN − F4（训练端 `Head` 在 fp16 qfeat 上） | **0（逐位相等）** | **0（逐位相等）** |
| F4 诊断值 − 实测差 | 0 | 0 |
| argmax 翻转 | 0 | 0 |
| 规则 D 翻转 | 0（F4 下共 60 次触发） | 0 |

## 4. 负责人的正式运行流程

```bash
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_20261007_r1; cd $X
DRV=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python    # 调度器 / 校验 / 分析
WRK=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python        # 有 torch：check --deep、测试
export PYTHONDONTWRITEBYTECODE=1
cp components_TEMPLATE.json components.json     # 填写所有 <...>，status=PRODUCTION，placeholder=false
CUDA_VISIBLE_DEVICES= $WRK components_v1.py check components.json --deep
cp PREREG_REDO_CLOSEDLOOP_DRAFT_ZH.md PREREG_REDO_CLOSEDLOOP_ZH.md   # 定稿（按需修改，然后写 sha 文件）
$DRV run_redo_closedloop_v1.py setup --components components.json --caps 10,0,10,10 --replace
CUDA_VISIBLE_DEVICES= $WRK tests/test_dryrun_v1.py --json tests/dryrun_result_production.json
$DRV smoke_driver_v1.py --indices 367,361         # 3 个 arm 依次跑，同一时间 1 个；之后跑校验器 --smoke 和分析
(setsid nohup $DRV run_redo_closedloop_v1.py schedule > scheduler.log 2>&1 < /dev/null &)
$DRV status_line_v1.py
$DRV redo_closedloop_validate_v1.py --json analysis/validate_final.json
$DRV redo_closedloop_compare_v1.py analysis/final.json analysis/final.md --validation analysis/validate_final.json
```

- `setup --replace` 会把旧配置存为 `package_config_superseded_<utc>.json`。已有正式运行（`runs/*_chunk*`）时，`setup` 拒绝执行。
- 冒烟目录 `runs/smoke_*` 不计入正式结果。校验器的 `--smoke` 模式会跳过其他组件下的冒烟目录。

## 5. 测试结果（2026-10-07，旧组件占位版）

| 测试 | 结果 | 文件 |
|---|---|---|
| dry-run | **全部通过**：8 个逐字节拷贝；全部 .py 可编译；components 派生 == 配置；F4 三个锚点各 1 次；runner 在已配置规则和 radius(∞) / box / halfdiag / memid 下 dry-run 编译通过；3 个 worker 的所有锚点各 1 次并可编译；grep 没有发现旧组件路径或数值；调度器环境检查通过（无教师变量，确认规则、BFIX、溯源表齐全，split val）；GPU 5 被拒绝 | `tests/dryrun_result_v1.json`，补丁后的文本在 `tests/dryrun/` |
| CPU F4 | 通过，见第 3 节 | `tests/f4_cpu_result_v1.json` |
| 冒烟 | 回合 367 和 361，3 个 arm 依次跑，同一时间 1 个。E1 在 GPU 4 上 1.6 min，head_q_dec 在 GPU 7 上 1.4 min，p3mh 在 GPU 6 上 6.4 min。启动时空闲显存 ≥ 24 GB，都在 train 采集调度器记录的其他用户峰值之内，不影响它的预算。没有 OOM | `tests/smoke_driver_v1.json` |
| 冒烟校验 | ok，0 个错误。6 条记录，32 个决策，26 次扫描；>5 m 的帧 196 个，<0.5 m 的帧 160 个。F4：20 个头决策的原生 dtype 都是 float32，fp32 诊断最大差 0.0052，argmax 和规则 D 翻转都是 0。规则 D 触发 3+3 次，P1 插入 2 次 | `tests/smoke_validate_v1.json` |
| 冒烟分析 | 代码路径跑通（2 个回合，数值无意义） | `tests/smoke_compare_v1.{json,md}` |
| 与 depthspin 对照 | 旧组件 + C0 下，6 个（arm, 回合）的动作序列、决策和最终 DTG 与 depthspin 重跑**逐位相同**。这两个回合上没有发生 BFIX 或 F4 事件 | `tests/smoke_vs_depthspin_v1.json` |

## 6. 成本与存储

**depthspin 重跑实测**（读取各 shard 的 `completion.json`）：

| arm | job-h | 每回合秒数 | 记录大小 |
|---|---|---|---|
| E1 | 57.2 | 206 | 0.76 GB |
| head_q_dec | 52.0 | 187 | 0.78 GB |
| p3mh_M5t09 | 135.3 | 487 | 1.50 GB |
| **合计** | **244.5** | — | **3.05 GB**（含 OOM 失败的 shard） |

- 墙钟 13.6 h（2026-10-06 16:58 到 10-07 06:34 UTC），758 个 shard，8 个失败后重排。
- 本次预计成本相近，约 230–270 job-h。在 GPU 4/6/7 上墙钟约 12–20 h，取决于其他用户的占用和 train 采集是否已结束。
- BFIX-b 和新的确认规则对步数的影响方向相反，净效果 **UNVERIFIED**。

**存储计划**

| 内容 | 大小 | 处理 |
|---|---|---|
| 记录、审计、日志 | 约 3.2–3.5 GB（每条记录多出约 4 KB 溯源表，head arm 每个决策多出一个小 f4 字典） | 永久保留，论文需要 |
| 冒烟 | 约 10 MB | 保留 |
| 视频、缓存、教师标签、requests | 0 | 不产生 |

## 7. 待负责人决定

1. 两个主要对比是否做多重比较校正（Holm）。草案不校正。
2. M5 未被采纳时 p3mh 使用 M0。但新 verifier 是在 M5t09 replay 上训练的，是否接受这种不一致？
3. head 训练行不足 5000 时（build-head 预计约 5100，可能通不过门槛），是否仍用新头跑闭环。
4. 正式冒烟用哪两个回合。默认用 367（sofa，旧 p3 有 P1 插入和规则 D）和 361（tv_monitor，短）。
