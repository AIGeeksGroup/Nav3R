# Nav3R：从三维重建到理解导航

本仓库整理了 Nav3R 的完整科研代码链路：多视角 RGB 经 zplusm 重建为带颜色与置信度的点云，点云经冻结的 Sonata/PointTransformerV3 编码为场景 token，再通过显式全局场景语义适配器接入冻结的 MTU3D `Query3DVLE`，用于开放词表目标定位与高层导航决策。

当前仓库同时交付三条可复现证据链：旧版在独立离线 OVON 留出决策上取得三种子 Ground `+4.58pp`；坐标修正后的同构模型完成 v179 的 66-episode Habitat ObjectNav 冻结复测；候选局部 layer3→layer4 融合模型 v182 则进一步完成 v187/v189/v191 在线验证。v191 的 320 个新 episode 上，正确 ZPlusM 点云相对冻结 MTU3D 基线的 SR@0.25 提升 `+10.63pp`、SPL@0.25 提升 `+0.03345`，场景聚类 95% CI 均支持正增益。离线 Ground/Joint 仍不能等同于闭环 SR/SPL，两类证据在仓库中分开报告。

## 最终采用的链路

```text
多视角 RGB + 已知 K/pose
  -> zplusm 深度/点云重建与尺度校准
  -> 5 cm 多视角几何一致性门
  -> canonical multi-window 点云（最多 131072 点）
  -> 冻结 Sonata/PTv3，多层恢复得到 1088 维点特征
  -> 确定性聚合为 256 个 768 维场景 token
  -> 64 维显式全局语义瓶颈，和 MTU3D 指令化候选交互
  -> 只对 grounding logits 加残差
  -> MTU3D decision logits 保持逐样本不变
  -> 不改变 argmax 的温度/偏置校准
```

最终没有继续把点云 token 追加进冻结 MTU3D 的 visual memory。实验表明，隐式 append 会引入额外噪声；交付版只保留显式的全局语义注意力路径，并冻结 Sonata/PTv3 与 MTU3D 主干。

## 最终离线结果

第四组全新确认决策集包含 5 个未参与训练的场景、每场 64 条决策，共 320 条。三个种子的平均结果：

| 指标 | 冻结 MTU3D | Nav3R 最终版 | 变化 |
|---|---:|---:|---:|
| Grounding accuracy | 35.3125% | 39.8958% | +4.5833 pp |
| Joint accuracy | 33.1250% | 34.2708% | +1.1458 pp |
| Mean loss | 0.836673 | 0.761728 | -0.074945 |
| Decision accuracy | 67.1875% | 67.1875% | 不变（设计约束） |

三个种子的 Joint 均为正提升，三个种子的 loss 均优于基线；`no_point_signal` 的离散指标严格回到基线。完整数字与因果审计位于 [`evidence/`](evidence/)。

扩大复测固定同一批权重，在 16 个与训练集、原确认集都无重叠的 HM3D 场景上每种子评估 1,024 条决策。三种子 Ground 均为正增益，Top-5 场景聚类 95% CI 为 `[+0.7161,+3.0599]pp`；Top-1 Ground/Joint 点估计为正但 CI 仍跨 0。详见 [`eval/offline_confirmatory4_expanded16/`](eval/offline_confirmatory4_expanded16/)。

## v179 闭环 ObjectNav 结果

v179 使用与旧 b64 同构、针对修正后 `official_world` 坐标系重新训练的三个冻结 adapter，在 66 个 episode、13 个场景上比较同一 MTU3D+Habitat GreedyGeodesicFollower 基线。三种子逐 episode 均值相对基线为：SR@0.10 `+1.01pp`、SPL@0.10 `+0.46pp`、按 MTU3D 不要求 STOP 的 SR@0.25 `+2.02pp`、SPL@0.25 `+0.77pp`、SoftSPL `+1.00pp`、最终 DTG `-0.237m`。原始记录和 264 个视频已上传 Hugging Face；冻结代码、selection、审计和轻量结果见 [`eval/objectnav_hm3d_v179/`](eval/objectnav_hm3d_v179/)。

注意：v179 与旧离线 `+4.58pp` 版本是同一架构谱系，不是同一 checkpoint。两组权重的文件 SHA 和张量指纹见 [`eval/objectnav_hm3d_v179/checkpoint_provenance.json`](eval/objectnav_hm3d_v179/checkpoint_provenance.json)。

## v182 / v187 / v189 / v191 候选局部融合结果

v182 不再把整幅点云平均成一个全局向量。它以每个 MTU3D candidate 为查询，读取最多 64 个 PTv3 局部点，并保留 0–0.5、0.5–1.5、1.5–3.0 m 三个距离壳层；融合残差只在冻结 MTU3D Spatial Reasoning Transformer 的 layer3 后、layer4 前注入一次。v187、v189、v191 均冻结同一个 v182 seed123 adapter，不再训练权重：v187 修复重建状态同步并验证 66 条主对比，v189 补齐因果对照，v191 增加 320 条新 episode。

| 在线数据 | Baseline SR@0.25 | Correct SR@0.25 | 差值 | Baseline SPL@0.25 | Correct SPL@0.25 | 差值 |
|---|---:|---:|---:|---:|---:|---:|
| v187 66 条 | 39.39% | 60.61% | +21.21 pp | 0.09282 | 0.15780 | +0.06498 |
| v191 新 320 条 | 41.88% | 52.50% | +10.63 pp | 0.09036 | 0.12380 | +0.03345 |
| 合并 386 条 | 41.45% | 53.89% | +12.44 pp | — | — | — |

v189 中 PTv3-zero 与 baseline 逐项一致，正确点云 SR@0.25 为 60.61%，raw RGB-D 为 42.42%，三个 wrong-scene 分别为 40.91%、45.45%、40.91%。完整代码、配置、预注册、分析器和轻量证据见 [`eval/objectnav_v182_v187_v189_v191/`](eval/objectnav_v182_v187_v189_v191/)；权重、逐 episode 原始记录和 1,620 个视频位于 HF `experiments/objectnav_v182_v187_v189_v191/`。

远程数据与视频使用 [`scripts/upload_hf_v179_from_h100.sh`](scripts/upload_hf_v179_from_h100.sh)
从 H100-1 直接发布到 Hugging Face；脚本在上传前后均做清单审计，不经本地中转。
2026-08-23 最终 Hub 审计通过：离线证据、v179 原始记录/视频和三个 adapter 均已存在，
审计结果见 [`eval/objectnav_hm3d_v179/results/hf_upload_audit_20260822.json`](eval/objectnav_hm3d_v179/results/hf_upload_audit_20260822.json)。

可见性说明：截至 2026-08-23，HF `AIGeeksGroup/Nav3R` 为 `private=true, gated=false`。
上述“已上传”表示获授权账户可以完整下载和复算，不表示匿名公开；若论文要求匿名复现，
需由仓库管理员另行批准改为 public。

## 目录

```text
nav3r/                 第一方重建、坐标、PTv3 与 MTU3D 拼接代码
scripts/               重建、表示门、训练、消融与交付验收脚本
configs/               数据划分、训练配置和公开路径模板
mvsplat/               MVSplat 源码快照（保留原许可证）
stream3r/              STream3R 源码快照（保留原许可证）
third_party/MTU3D/     MTU3D 源码快照（不含权重）
third_party/PointTransformerV3/  PTv3 源码快照（不含权重）
eval/                  重建评测、离线复测、v179 与 v182/v187/v189/v191 复现包
evidence/              轻量 JSON 指标、清单与因果审计
docs/                  中文总结、复现、权重和数据说明
```

## 仓库不包含

- Sonata、MTU3D、zplusm 或任何 adapter/checkpoint（adapter 与实验数据发布在 HF，不进入 Git）；
- HM3D、OVON、RGB-D、点云、预计算特征或训练/测试样本；
- SSH 密钥、服务器地址、账号、日志、缓存或进程状态。

所需外部文件、SHA256 与建议目录见 [`docs/权重与数据说明.md`](docs/权重与数据说明.md)。

## 快速检查

仅检查公开包完整性和 Python 语法，不会下载模型或数据：

```bash
python scripts/verify_public_release.py
python -m compileall -q nav3r scripts
```

CPU 接口测试（需要先安装 PyTorch、NumPy、SciPy 等依赖）：

```bash
pytest -q \
  nav3r/tests/test_ptv3_navr1_bridge.py \
  nav3r/tests/test_ptv3_training_aux_loss.py \
  nav3r/tests/test_ptv3_multiwindow_pipeline.py \
  nav3r/tests/test_zplusm_rgb_scale_gate.py \
  nav3r/tests/test_zplusm_pointcloud_geometry.py
```

详细方法、尝试过程和证据边界见 [`docs/20260822_Nav3R_ZPlusM_PTv3_MTU3D融合实验完整总结.md`](docs/20260822_Nav3R_ZPlusM_PTv3_MTU3D融合实验完整总结.md)。旧离线入口见 [`docs/复现与运行指南.md`](docs/复现与运行指南.md)，扩大离线入口见 [`eval/offline_confirmatory4_expanded16/README.md`](eval/offline_confirmatory4_expanded16/README.md)，v179 在线入口见 [`eval/objectnav_hm3d_v179/README.md`](eval/objectnav_hm3d_v179/README.md)，当前候选局部融合入口见 [`eval/objectnav_v182_v187_v189_v191/README.md`](eval/objectnav_v182_v187_v189_v191/README.md)。

## 许可证与上游代码

第三方源码仍受各自许可证约束，详见 [`THIRD_PARTY.md`](THIRD_PARTY.md) 及各子目录的 `LICENSE`。Sonata 权重为 CC-BY-NC 4.0；模型与数据是否可再分发须以原始项目条款为准。
