# 点记忆策略只用 train 的重新选择（build-m5，2026-10-07）

**包**：`publication/bare_redo_m5select_20261007_r1/`

**状态**：代码已搭好并完成测试，**未做全量运行**。全量运行需要以下前提：
- 采集完成：184 个 TA 回合都有完整记录。截至 10:14 UTC 有 50 个。
- GT v2 和标签 v2 全量完成。
- build-head 已交付中位 seed 的头和 θ_D。
- build-p1 已交付 S1（gate 已通过）、verifier、Platt 和 θ_q。
- 负责人已确认 `PREREG_M5SELECT_DRAFT_ZH.md`。

**依据**：
- `reports/redo_20261007/PLAN_REDO_ZH.md` 第 2 节；
- `recipes/recipe_select.md` A 节；
- 原包 `bare_memhorizon_20261001_r1`（`PREREG_MEMHORIZON_ZH.md`、`mh_replay_v3.py`、`mh_eval_v1.py`）。

**规则**：
- 只写本包目录。其他包一律只读，也不写字节码（`PYTHONDONTWRITEBYTECODE=1`，代码里也设了 `sys.dont_write_bytecode`）。
- GPU 只用 5 号卡，只跑 PTv3/torch，不跑 habitat。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `m5_common_v2.py` | 共用模块，只依赖 numpy：<br>• `components.json` 的读取与校验：sha 一致、无空值，θ_D 和 θ_q 与来源一致；<br>• 代码 pin：部署包的 `p1_proposals.py` / `f3_head_infer.py`，以及 `mh_policy_patch.py`、`mh_replay_v3.py`、`p1v2_common.py`、`p1_stream_rows_v2.py`，按路径导入，并校验 sha；<br>• 策略网格：断言 `mh_policy_patch.POLICY_SPECS` = 预注册表 = `mh_replay_v3.POLICIES`；<br>• v1 常量和 `boot`（逐字照抄）；采纳 spec；闭环 arm 片段 |
| `m5_mapstate_v2.py` | `GridMapState`：继承 build-p1 的 `p1v2_common.MapState`（事务回滚），lru 和 protect 的 merge 直接用它的；nearest、hybrid、twotier、range 调用 `mh_replay_v3.MapState` 的原方法。**两处都没有复制代码** |
| `m5_ta_rows_v2.py` | 第 1 步，CPU：从同一采集的 `head_*.npz` 计算 TA 身份头行，包括 fused、规则 D、P_raw，以及头缓存与 inflow 的对齐情况 |
| `m5_replay_v2.py` | 第 2 步，GPU 5：12 种策略流式 replay。只写 jsonl 行，不落任何点云或缓存 |
| `mh_eval_v2.py` | 第 3 步，CPU，numpy 环境：对齐 OSG、召回、导航代理、开销、选择、TA confirmation 门、采纳 |
| `m5_fill_components_v1.py` | 用 build-head / build-p1 的产物填写 `components_NEW_TEMPLATE.json`，生成 `components_NEW.json`。不会覆盖已有文件 |
| `components_NEW_TEMPLATE.json` | 新组件模板。含空值，所有脚本都会拒绝它 |
| `components_OLD_PLACEHOLDER.json` | 当前部署的组件，即 depthspin 包 `p3mh_M5t09` arm，加上 build-gt 的冒烟 GT 和标签。**只用于代码测试**：没有 `--allow-code-test-components` 时被拒绝，输出被强制写到 `tests/` |
| `run_m5select_v2.sh` | 生产链，按 `STAGE=fill\|rows\|replay\|eval` 执行（未启动） |
| `PREREG_M5SELECT_DRAFT_ZH.md` | 预注册草案 |
| `tests/` | 测试脚本和小结果，见第 4 节 |

## 2. 生产运行顺序

```bash
cd $R/publication/bare_redo_m5select_20261007_r1
STAGE=fill   bash run_m5select_v2.sh   # 生成 components_NEW.json；θ_D 没有选出时需要加 FILL_ARGS=--allow-rule-d-off，并经负责人同意
STAGE=rows   bash run_m5select_v2.sh   # runs/ta_rows_v2.json
NSH=4 STAGE=replay bash run_m5select_v2.sh   # runs/replay_v2/shard_*.jsonl，可续跑
STAGE=eval   bash run_m5select_v2.sh   # runs/mh_eval_v2.json；有 TA 回合缺失时会拒绝，除非 EVAL_ARGS=--allow-missing-ta
```

- `runs/mh_eval_v2.json` 中的 `adopted_memory_policy` 和 `closed_loop_arm_fragment` 就是闭环 arm 要用的字段。
- 格式与 `bare_depthspin_rerun_20261006_r1` 的 `arms.p3mh_M5t09` 完全相同，测试中逐字段、键顺序都一致。
- 没有策略被采纳时，`memory_policy` 为 null，即闭环 arm 不打 mh 补丁。

## 3. 相对 v1（mh_replay_v3 / mh_eval_v1）的变化

规则、网格、门不变；详见预注册草案第 2、3 节。

- **数据**：新采集。TA 的 184 个回合不变，已核对全部在 `selection_train600.json` 中。
- **回滚**：v1 遇到回滚只能剔除回合；v2 正确重放。
- **组件**：全部由 `components.json` 指定，v1 的硬编码常量 `U/S/L/AN/THETA/THETA_D` 都已去掉。
- **成功口径**：导航代理用 `success_010m`。v1 用的是 StopSR@0.25。
- **采纳**：只看 TA confirmation 门；val 闭环只作报告。
- **自检扩展**：
  - M0 检查新增 count 和 PTv3 点数两项；
  - P1 与部署 `propose` 的一致性检查从前 3 个增加到前 5 个，不一致即报错；
  - 新增标签候选序号和 step 对齐检查。
- **编码去重**：同一决策上输入完全相同的策略共用一次编码。
- **新增报告**：F1 语义的导航代理、另一成功口径、各类丢弃计数、M6 发散下界。

## 4. 测试结果（2026-10-07，全部使用 OLD 组件，数值不能用于选择）

| 测试 | 结果 |
|---|---|
| 组件校验 | OLD 文件不加标志时被拒；模板因 10 个空值被拒；网格 = 补丁 = v3（12 种） |
| `t_mapstate_equiv_v1`（CPU）<br>3 个回合，37 个决策：2efecb87（非 TA，有 1 次首 merge 回滚，24 个决策）、1917a9bf、0a6ed8ab | 12 种策略在每个决策上都与"v3 MapState 只喂有效 merge"的结果完全相同（地图、粗层、保护集），37/37；M0 = 记录 sha，37/37。<br>**阴性对照**：不处理回滚的 v3 在回滚回合上 M0 为 0/24 |
| `replay_ta_stub`（GPU 5）<br>TA 回合 1917a9bf（selection）、10e5f8e5、0a6ed8ab（confirmation）；M0 / M5t09 / M4；**合成 GT 标签** | 19 个决策，M0 的 sha、step、count、PTv3 点数都是 19/19；与部署 `propose` 一致 5/5；Morton 对齐精确；峰值 2.3 GiB；约 3.5 s/决策 |
| `replay_smoke_gt`（GPU 5）<br>`smoke_cap_g4` 的 2 个回合（非 TA，training 分区）；M0 / M6 / M1a；**真实的冒烟 GT v2** | 18/18 M0 检查通过，GT step 18/18。fbbc14a6 的回滚在 3 种策略下都正确处理。成功的 bed 回合中，q 0.97 的提议纯度为 0.82–0.87 |
| 去重开 / 关对比 | 18 行的地图、点数、提议数完全相同；q 最大差 0.008（PTv3 非确定性），纯度完全相同 |
| 全部 12 种策略，1 个 TA 回合 | 6 个决策 94 s（15.7 s/决策），峰值 2.86 GiB，0 错误；编码复用 35/72 行 |
| TA 行 | 19 行，头缓存与 inflow 逐位相同 19/19；与部署 `F3Head.apply` 的 fused 逐位相等 19/19，规则 D 一致 19/19（其中 5 次触发） |
| 标签 v2 对齐（冒烟） | 18/18：候选数、候选序号、step 都一致 |
| eval（合成标签） | 跑通，0 丢弃；正确地没有采纳任何策略 |
| 合成"门"测试 | 给 M5t09 加一个完美提议 → 排名第一、通过门、被采纳，spec 等于部署值 |
| 合成"排除"测试 | 1 个回合 M0 sha 被标为失败 → 7 个决策被剔除；1 行报错 → 该决策退出 common，对应回合退出导航代理 |
| arm 片段 | 用 OLD 组件生成的片段与部署 arm 逐字段相等，键顺序和 mh 补丁 sha 也一致 |

## 5. 成本（估计，UNVERIFIED）

**决策数**
- 已完成的 TA 回合平均约 7.9 个决策，184 个回合约 1,450 个决策。
- 先完成的是短回合，所以估计偏低，按 1,450–2,000 计算。

**replay**
- 约 16–25 s/决策/进程，主要是 CPU 开销：12 个地图的 merge 和 12 次预处理。真正的 PTv3 编码每次只要 0.15–0.25 s。
- 合计约 7–14 进程·小时。
- GPU 5 上开 4 个进程：墙钟约 2–3.5 h，每个进程显存约 3–4 GB，CPU 32 线程。
- 真正的 GPU 计算不到 1 GPU-h，按占卡时间算约 8–14 GPU-h（GPU 5，利用率低）。

**其他步骤**：TA 行约 1–2 min（CPU）；eval 约 1 min。

## 6. 存储

| 内容 | 大小 | 处理 |
|---|---|---|
| `runs/replay_v2/*.jsonl` | 约 9 KB/决策，共 15–20 MB | 保留 |
| `runs/ta_rows_v2.json` | 约 5 KB/决策，共 7–10 MB | 保留 |
| `runs/mh_eval_v2.json` | 约 0.1–0.3 MB | 保留 |
| sha 清单 | — | 保留 |
| 测试 `tests/` | 约 0.7 MB | 保留 |

- 不写点云、编码、视频或任何打包文件。
- 本流水线读取的 inflow（约 5–7 GB）和 GT 点云属于采集包和 build-gt 包，删除与否由用户决定。

## 7. 待定事项

见预注册草案第 6 节：
- 导航代理是否改用 F1 语义；
- 用 `positives` 还是 `positives_voxdedup`；
- 纯度规则；
- M6 的反事实近似；
- TA 回合缺失时是否放行；
- 若干已知局限。
