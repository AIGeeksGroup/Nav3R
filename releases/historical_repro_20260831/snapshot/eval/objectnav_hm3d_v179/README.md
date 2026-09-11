# v179：全局语义 b64 的 66-episode ObjectNav 冻结复测

该目录提供 v179 的冻结代码快照、便携运行入口、预注册 selection、逐 episode 汇总、审计与完整中文报告。原始 JSONL 和 264 个 MP4 不进入 Git，发布在 [AIGeeksGroup/Nav3R](https://huggingface.co/AIGeeksGroup/Nav3R) 的 `experiments/objectnav_v179_global_semantic_b64_large66/` 目录。

H100-1 上的远程直传入口为
[`scripts/upload_hf_v179_from_h100.sh`](../../scripts/upload_hf_v179_from_h100.sh)。
它先校验旧离线包、v179 316 个文件及三个 adapter SHA，再从远程直接上传并用 Hub API
复核文件清单；脚本不接收 token 参数，也不会把模型、数据或 token 下载到本机。

## 先读结论

- 规模：66 个 HM3D ObjectNav-v2 episode、13 个场景，baseline 与 seed42/123/777 共 264 条轨迹和 264 个视频。
- 三种子逐 episode 均值相对 baseline：SR@0.10 `+1.01pp`、SPL@0.10 `+0.46pp`、按 MTU3D 不要求 STOP 的 SR@0.25 `+2.02pp`、SPL@0.25 `+0.77pp`、SoftSPL `+1.00pp`、最终 DTG `-0.237m`。
- 2026-08-22 统计更正：首版分析器误把 Habitat `0.10m` 的 STOP 要求复用于 MTU3D `0.25m`；修正只重算派生汇总，264 条原始轨迹和视频完全不变，并有回归测试锁定两种口径。
- 点估计全部正向，但场景聚类置信区间仍跨 0；本轮没有同批坐标破坏组，因此这是当前最好的大样本在线主效应趋势，不是充分的几何因果结论。

## 权重身份说明

v179 使用 `official_ovon_world_v10` 三种子 adapter。它们与旧 H800 `global_semantic_v2_b64_noappend_confirmatory4` 采用相同架构，但针对修正后的 MTU3D `official_world` 坐标系重新训练，张量并不相同。完整文件 SHA 和归一化 state-dict 指纹见 [`checkpoint_provenance.json`](checkpoint_provenance.json)。论文中不得把 v179 写成旧 `+4.58pp` checkpoint 文件本身的在线复测。

## 目录

```text
code_snapshot/runtime/physbench_ggf_v16/  实际运行的 GGF runner/worker 与审计脚本
code_snapshot/experiment/                v179 selection、预注册、启动与分析脚本
code_snapshot/nav3r/                     运行时递归依赖的精确 Nav3R 源码
code_snapshot/third_party/MTU3D/         本实验实际使用的 MTU3D 改动文件
results/                                 轻量结果、逐 episode CSV、审计和报告
run_one_shard.sh                         去除机器绝对路径的便携单分片入口
```

`code_snapshot/SHA256SUMS.txt` 固定了 33 个实际运行源文件。仓库根目录中相应 Nav3R/MTU3D 文件已同步为该快照版本，快照目录仍保留用于论文 provenance。

HF 数据根的全量清单包含 316 个文件，`controller/HF_PUBLICATION_SHA256SUMS.txt` 自身 SHA256 为 `48c0def8e78ee48a711197d562e23ba51041008da9ad779e724695e1d02f5674`。其中 264 个文件是逐 episode MP4，其余为原始 JSONL、selection、预注册、provenance、审计、日志和修正后的汇总。最终 Hub API 审计通过，仓库列出 342 个文件；离线清单、v179 清单与三个 adapter 检查均为 true，完整列表和 listing SHA 见 [`results/hf_upload_audit_20260822.json`](results/hf_upload_audit_20260822.json)。

## 数据与权重

用户需要自行取得 HM3D/HM3D-Semantics 和 ObjectNav-v2 episode。仓库与 HF 发布包均不重新分发 HM3D GLB、navmesh、RGB-D 或衍生场景点云。HF 只保存可公开的 adapter、逐决策/逐 episode 结果、代码关联清单和视频。

v179 必须使用以下核心 SHA：

| 组件 | SHA256 |
|---|---|
| MTU3D Stage-1 | `8d064237059b673eb0d93594fcc9d1f927afa4e8bd4fbb9ec0199c87bef42de0` |
| MTU3D Stage-2 official-world | `cf3dd7762e3078407eea4a544cbac9d3df09b2bc60c8770b0eee320df2a03254` |
| Sonata/PTv3 | `c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50` |
| ZPlusM | `68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1` |
| selection | `3b83f0df74191430b0377a139868101ef685ce4b034e919e0f6ab34281a59515` |

## 运行

先设置外部运行根目录和已授权的数据/权重；所有变量都可覆盖：

```bash
export NAV3R_RUNTIME_ROOT=/path/to/nav3r-runtime
export NAV3R_REPO_ROOT="$PWD"
export OBJECTNAV_DATASET_ROOT=/path/to/objectnav_hm3d_v2
export HM3D_SCENE_ROOT=/path/to/hm3d

# 单分片示例：seed123，GPU 5，episode 0--10
bash eval/objectnav_hm3d_v179/run_one_shard.sh \
  nav3r_zplusm_mtu3d 123 5 0,1,2,3,4,5,6,7,8,9,10
```

原始八分片调度和所有绝对路径原样保留在 `code_snapshot/experiment/start_v179_large66.sh`，便携入口只替换路径解析，不改变模型、指标、动作或阈值。运行后使用：

```bash
python eval/objectnav_hm3d_v179/code_snapshot/experiment/analyze_v179_large66.py --help
python eval/objectnav_hm3d_v179/code_snapshot/experiment/analyze_v179_mechanism.py --help
```

完整实验解释见 [`results/v179旧全局语义b64大样本ObjectNav复测报告_20260822.md`](results/v179旧全局语义b64大样本ObjectNav复测报告_20260822.md) 和 [`../../docs/20260822_Nav3R_ZPlusM_PTv3_MTU3D融合实验完整总结.md`](../../docs/20260822_Nav3R_ZPlusM_PTv3_MTU3D融合实验完整总结.md)。
