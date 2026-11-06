# 预注册草案：重做后的导航闭环（3 个 arm × 1000 个 val 回合，2026-10-07）

**状态：草案。** 负责人确认后，原样复制为 `PREREG_REDO_CLOSEDLOOP_ZH.md`（定稿），再运行 `setup --replace` 把定稿的 sha 固定进 `package_config.json`。调度器在定稿 sha 没有固定之前拒绝启动正式运行。定稿必须写在任何正式闭环结果出现之前。

## 授权与依据

- 用户 2026-10-07："训练侧和理解侧都要重做……训练侧重跑完之后要重跑导航侧闭环"。
- 用户的决定（2026-10-07）：
  - 通用确认规则，所有 arm 共用，参数只在 train 上选；
  - 机制 B 采用 B-a + B-b；
  - 选参指标为标准 SR@0.10；
  - 确认规则只有在 CI 下界 > 0 时才采纳；
  - M5 只用 train TA 门决定是否采纳；
  - 不保存无关文件。
- 总方案：`reports/redo_20261007/PLAN_REDO_ZH.md` 第 5 节。
- 上一次闭环（只作对照）：`publication/bare_depthspin_rerun_20261006_r1`。

## 1. 方法组件只有一个来源：`components.json`

所有 arm 的所有组件都只从同一个 `components.json` 读取。
- 格式见 `components_TEMPLATE.json`，加载和校验见 `components_v1.py`。
- runner、worker、调度器里不写死任何组件路径或数值（`tests/test_dryrun_v1.py` 用 grep 检查）。

| 组件 | 用在哪些 arm | 来源（train 侧产物） | 校验 |
|---|---|---|---|
| 确认规则 C（`NAV3R_CONFIRM_RULE`） | 3 个 arm 相同 | `bare_redo_confirm_select_20261007_r1/stop_params.json` 的 `confirm_rule` | 规则名和参数合法；与来源文件逐值相等 |
| BFIX | 3 个 arm | 用户决定 a+b | 固定为 `a+b` |
| M1/M2 stop flags | 只用于 head_q_dec、p3mh（E1 没有） | 同上 `runner_stop_flags` | 逐字相等；记录中的 `stop_rule_v1` 逐项核对 |
| 身份头 checkpoint | head_q_dec、p3mh | `bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s<中位种子>/best_head.pt` | sha256；结构 qfeat+logit / 256 |
| θ_D | head_q_dec、p3mh | `dec_override/dec_override_calibration_v2.json` | 完整浮点数，与来源相等 |
| S1 backbone、pointsem 头 | p3mh | `bare_redo_p1_20261007_r1/runs/s1_ft_v2/` | sha256 |
| verifier、calibration（Platt a, b） | p3mh | `runs/verifier_v2_purity30/` | sha256；a、b 与 calibration json 逐值相等 |
| θ_q | p3mh | `runs/verifier_v2_purity30/theta_q.json` 的 `theta_q` | 与来源相等 |
| P1 常数 | p3mh | 事先固定：τ 0.5、minpts 30、前 16 个簇 | 断言 |
| 记忆策略 | p3mh | `bare_redo_m5select_20261007_r1` 的采纳结果：采纳则为 M5t09，否则为 M0（LRU 131072） | 必须等于 `mh_policy_patch.POLICY_SPECS` 中的条目 |
| 点云预处理 | p3mh | 部署配置：LRU、percentile 5、uniform 超上限、recon_fix aspect | 断言 |

`PRODUCTION` 状态下，每个数值都必须给出来源文件、sha256 和指针。加载器逐值比对来源；`setup` 时检查一次，之后每个 shard 启动时再检查一次。

每条记录的 `nav3r_component_sha256` 都写入该 arm 的完整溯源表，内容包括：
- `components.json` 的 sha；
- 全部运行代码的 sha 和组件文件的 sha；
- 确认规则、stop flags、θ_D、θ_q、Platt、P1 常数、记忆策略、F4。

旧组件版 `components_OLDPLACEHOLDER.json` **只用于代码和冒烟测试**，调度器会拒绝用它做正式运行。

## 2. 协议

**runner**：`redo_runner_entry_v1.py`，与 train 采集包逐字节相同（sha `5ab0be69…`）。

- **沿用 depthspin 的全部修正**：
  - 深度裁剪平面恢复 habitat-sim 默认值；
  - 占据图中 > 5 m 的深度截为 5 m；
  - 每次决策前做 12×30° 扫描；
  - navmesh 按 r 0.17 / h 1.41 / climb 0.10 / cell 0.05 重新烘焙，并核对指纹。
- **BFIX-a**：失败物体回退时，只把落在失败或被否决目标 1.0 m 以内的 raw 物体选择改投 frontier。
- **BFIX-b**：物体目标不受动作预算限制。
- **CONF**：确认规则取 `components.json` 中的 C，3 个 arm 相同。
- **REC**：
  - `depth_range_m` 记为 [0.01, 1000]；
  - 记录为严格 JSON；
  - 写入组件溯源表。
- **TEACH**：永不启用。
  - 调度器会删除 `NAV3R_TEACHER_PATH` 并断言它不存在；
  - runner 本身也会断言只有 split = train 时才能写教师标签。

**F4**：身份头看到的 MTU3D query 特征按训练时的精度取整，即 `.half().float()`。
- 实现方式：对逐字节相同的部署文件 `f3_head_infer.py` 做运行时锚点补丁 `f4_head_patch.py`，每个锚点断言唯一。
- 每个决策的头审计里还会记录：同一个头在原生 fp32 特征上的输出差，以及 argmax 和规则 D 是否会因此不同。这些只作诊断，不参与控制。

**不变的部分**：
- 冻结的 MTU3D 策略和权重；
- 500 步上限；
- 成功判定：到全部官方视点的距离 < 0.10 m；
- 类别名照旧使用数据集原名，不做映射；
- 相机参数、动作、跟随器。

## 3. Arms 与回合

| arm | 内容 |
|---|---|
| E1 | 裸 MTU3D + 确认规则 C + BFIX a+b。不加头、规则 D、M1/M2、P1。 |
| head_q_dec | 身份头（F4）+ 规则 D（θ_D）+ M1/M2 + C + BFIX |
| p3mh | head_q_dec 的全部内容 + P1（S1、pointsem、verifier、Platt、θ_q，τ 0.5 / minpts 30 / 前 16 个簇）+ 记忆策略（M5t09 或 M0） |

- **回合**：全部 1000 个官方 val 回合，`selection1000.json`（sha `307ec8e4…`），与 navfix 和 depthspin 相同。
- **排队**：每 4 个回合一块，3 个 arm 交替，ORDER_SEED 20261007。排队顺序不影响结果。

## 4. 指标（重新烘焙的 navmesh 上）

- **标准 SR**：调用 STOP，且最终 DTG（到全部官方视点）< 0.10 m。
- **StopSR@0.25**：STOP 且 DTG ≤ 0.25 m。
- **MTU3D 口径 SR**：DTG ≤ 0.25 m，不要求 STOP。
- **其他**：SPL（0.10 m 口径）、SoftSPL、最终 DTG 中位数、步数、决策次数、扫描次数。

## 5. 分析（预先固定，全部报告，不据结果做选择）

脚本：`redo_closedloop_compare_v1.py`，其 sha 在定稿时随 `setup` 一并固定。

1. **主要对比**（两个，均为标准 SR@0.10，全部 1000 个回合）：
   - **p3mh − head_q_dec**：点云分支相对身份头栈的增益；
   - **head_q_dec − E1**：身份头栈相对裸 MTU3D 的增益。

   统计方法：
   - 按场景聚类的配对 bootstrap，10,000 次，seed 20261007，95% 百分位 CI；
   - 场景符号翻转检验，200,000 次随机翻转，双侧 p 值。

   多重比较：草案**不做校正**，两个对比各自报告 CI 和 p 值。是否改用 Holm 由负责人在定稿时决定。
2. **次要指标**：上述两个对比在 StopSR@0.25、SPL、MTU3D SR 上的结果；另报告 p3mh − E1。
3. **half0 / half1 子集**：用 `bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json`（sha `d773a924…`）划分，给出同样的表格。
   - **说明**：重做后所有选参都在 train 上完成，half0 / half1 **不再是选择集或开发集**，只为与以往闭环保持可比而报告，不单独下结论。
4. **新旧对比**（只作描述）：每个 arm 与 depthspin 重跑在同一批回合上配对比较（E1↔E1，head_q_dec↔head_q_dec，p3mh↔p3mh_M5t09）。
   - 差异是新组件、确认规则、BFIX 和 F4 的合并效果，无法拆开归因。
5. **按类别的 SR**：只作描述。
6. **F4 诊断**（只作描述，来自校验器）：如果改用 fp32 特征，有多大比例的决策会改变 argmax 或规则 D 的结果。

**解释规则**：
- 结论只依据主要对比的 CI。
- 不在 val 上做任何再选择或调参。
- 不引入任何与类别相关的规则。
- 看到结果后不修改本分析。

## 6. 有效性检查（任何一条不满足就停下诊断）

由 `redo_closedloop_validate_v1.py` 执行，并在运行过程中由调度器审计。

- **数量**：每个 arm 的完整记录正好是 `selection1000.json` 的 1000 个回合；重复记录视为错误。
- **溯源**：
  - 每条记录的 `nav3r_component_sha256` 等于 `package_config` 中该 arm 的溯源表；
  - `launch.json` 中的 arm、规格和 components sha 与配置一致；
  - 审计行带有 components sha。
- **确认规则**：
  - 每个决策的 `nav3r_confirm.rule` 等于 C；
  - 用 runner 中原样截取的规则函数重算计数和 clause，必须与记录一致。
- **BFIX**：
  - B-b：物体目标之后不出现 budget 重决策；
  - B-a：回退标志等于"（失败原因或 M2 否决）且在 1.0 m 内，或被拒的重选"。
- **stop 规则**：
  - 记录中的 `stop_rule_v1` 与该 arm 的 flags 一致；
  - E1 为 waypoint，不设任何 logit 门。
- **头与 F4**：
  - head arm 每个决策都有头审计，checkpoint、inputs、hidden、θ_D 与组件一致，并标明 F4 = fp16；
  - E1 没有头审计。
- **P1**：p3mh 每个决策的 `nav3r_p1_constants` 等于组件中的 θ_q、τ、minpts、前 16、Platt 和记忆策略。
- **深度、扫描、navmesh**：与 depthspin 预注册相同。
  - 读回的 near ≤ 0.0101、far ≥ 999；
  - 合计应同时出现 > 5 m 的帧和 < 0.5 m 的帧；
  - 扫描结构检查（`depthspin_validate_v1.check_record`）；
  - navmesh 指纹等于 `navfix_expected_fp.json`。
- **worker 不变量**：与 depthspin 相同，即 baseline 与 native 完全一致、写入关闭、冻结参数版本不变、没有梯度。
- **存储**：不出现视频、点云缓存、教师标签或 requests 目录。
- **冒烟测试**：先用正式组件对每个 arm 做 1 次 2 回合冒烟，全部通过后才启动全量。

## 7. 资源与存储

- **GPU**：habitat 作业只用 GPU 4/6/7（GPU 5 会 SIGABRT），cap 为 10/0/10/10。
- **显存预算**：沿用 v2 预算调度。
  - job_mib：E1 5000 / head_q_dec 4800 / p3mh 11800；margin 2560；
  - 其他用户按近 2 小时的峰值计算；
  - 只把本包的 shard 记为本方。
- **OOM**：只重排缺失的回合，最多 3 次。
- **成本参照**：depthspin 重跑实测 244.5 job-h（E1 57.2 / head_q_dec 52.0 / p3mh 135.3），墙钟 13.6 h。
  - 本次预计相近。BFIX-b 可能让物体段走得更长，确认规则可能让 STOP 更早，两者方向相反，净效果 **UNVERIFIED**。
- **存储**：只写记录和审计，约 3–3.5 GB，永久保留。不写视频，交换文件放在 /dev/shm。

## 8. 已知局限（事先说明）

- 所有阈值都在 bare（E1）驱动的 train 轨迹上选出，而 head arm 的轨迹会有所不同，存在分布偏移。
- 以下几点与 depthspin 相同，不在本次修复范围内，只作披露：
  - frontier 生成器与官方实现不同（H3）；
  - 低层跟随器是 oracle navmesh（有特权）；
  - 类别名没有映射（H1）。
- θ_q 的反事实只是一阶近似。
- PTv3 编码器本身不确定，因此 p3mh 无法逐位复现。


## 定稿决定（负责人，2026-10-07 约 18:50 UTC，写于任何正式闭环结果之前）

以上草案逐字生效。补充与更正如下：

1. **多重比较**
   - 两个主要对比都报告原始的 bootstrap CI 和符号翻转 p 值，同时报告 **Holm 校正后的 p 值**（共 2 个检验）。
   - 结论依据 CI；Holm 校正后的 p 值一并列出。

2. **文件与版本更正**
   - verifier、calibration、theta_q 的实际来源是 `bare_redo_p1_20261007_r1/runs/verifier_v2_1_purity30/`。这是 build-p1 v2_1，即审阅 RISK-2/3/4 的修复版本；草案中写的是 v2 目录。
   - 记忆策略的来源是 `bare_redo_m5select_20261007_r1/runs/mh_eval_v2_3.json`。
   - 运行使用 v1_1 文件：`components_v1_1.py`、`run_redo_closedloop_v1_1.py`、`redo_closedloop_validate_v1_1.py`、`smoke_driver_v1_1.py`。

3. **组件取值**：`components.json`（sha e1e59dfc…）由 `fill_closedloop_components_v1.py` 从各产物读取，并固定 sha：

   | 组件 | 取值 |
   |---|---|
   | 确认规则 | C0（阶段 C 的 CI 门没有通过，保留 C0） |
   | M1/M2 | τ 1.0，L −2.837299108505249，L_v −2.837299108505249 |
   | 身份头 | s_q_mlp_s777（sha d61896e6…） |
   | θ_D | −2.452245521545417 |
   | S1 | s1_ft_v2（启动门通过） |
   | verifier | seed 123 |
   | Platt | a 0.3573775190704389，b −1.1643000513971726 |
   | θ_q | 0.3 |
   | 记忆策略 | M5t09（在 train TA 门上再次被采纳） |

4. **arm 名称**：p3 arm 在本包中名为 `p3mh`，记忆策略为 M5t09。

5. **文件记录**：本定稿文件在 18:48 第一次写入时出了错——ssh 双引号里的反引号被远端 shell 执行，导致本节的文件名丢失。现已删除重建，内容以本版为准。当时的错误写入没有被任何程序使用，`setup` 也尚未执行。
