# v182 / v187 / v189 / v191 复现完整性审计

## 结论

发布包足以完成两类复现：

1. 不启动 Habitat，直接从逐 episode JSONL 重算 v187/v189/v191 的全部表格、配对差值、场景聚类 bootstrap 和视频审计；
2. 在用户自行取得 HM3D、ObjectNav-v2 与公开上游权重后，重新训练 v182 三种子并重跑 Habitat 闭环。

它不是一个“下载后零配置运行”的容器镜像。CUDA、Habitat-Sim、MTU3D、Sonata/PTv3、ZPlusM、MVSplat、FastSAM 及受许可约束的 HM3D 必须由复现者安装或下载，路径由 `paths.env.example` 提供。

## 已验证内容

- GitHub 包不含 checkpoint、场景、点云、RGB-D、视频、token 或私钥；仓库级敏感信息和大文件检查通过。
- `code_snapshot/nav3r/` 与 `code_snapshot/scripts/` 包含 v182 训练、v183 安全仲裁、v185/v186 状态同步、ObjectNav worker、指标与视频审计的依赖闭包；两个与本实验无关且含旧机器私有绝对路径的 legacy H800 launcher 已从发布快照移除。
- v182/v183/worker/state-sync 相关测试 34/34 通过；v189/v191 分析测试 14/14 通过。
- HF 发布目录包含 v182 三种子 final adapter、三种子 source adapter、冻结 v132 task adapter、训练契约、所有逐 episode 记录及 1,620 个 MP4；还包含 v189 固定 wrong-scene bank、v183 机制报告和 v187/v191 固定 selection。
- HF 发布源含 2,266 个文件；其 `SHA256SUMS` 有 2,265 个条目并通过远程源复核。三种子和任务 adapter 的独立 SHA 记录在 `release_manifest.json`。
- v187/v189/v191 的 provenance 均引用 v182 seed123 final adapter，SHA 为 `39650e...b437b`。
- v189 当前分析器对原始输入回放，生成的 `analysis.json` 与正式归档结果 SHA256 完全相同：`eefa99...96a78`。

## Hugging Face 在线验收

2026-08-31 再次对 Hub revision `ad2226d69f940d834e1d33f5f6d028be040d5824` 完成全量在线树审计：2,266 个文件、13,920,164,321 bytes；其中 1,620 个 MP4（v187 198、v189 462、v191 960）。1,716 个 LFS 文件按 SHA256 与远程发布源逐项一致，550 个普通 Git blob 按 Git SHA-1 逐项一致，错误数为 0。机器可读结果见 `hf_current_full_audit_20260831.json`。

该 HF 仓库在审计时为 `private=true, gated=false`：获授权账户可以下载，匿名复现仍需仓库管理员将其公开。

## 历史源码边界

正式预注册保留了运行当时的每个源码 SHA。此前发布包有两处历史源文件缺口，现已恢复并分层保存：

- `run_mtu3d_objectnav_ab.py`：已通过只反向撤销后续两处 VLN-CE-only 修改，恢复到 `17ad9d...e288`；恢复源码、代码快照和 v187/v189/v191 预注册三者 SHA 一致。运行日生成的 CPython 3.9 bytecode 仍在远程并已归档作为辅助证据。
- v189 analyzer：正式原件已恢复到 `cd29d8...386d`，保存在 `historical_sources/v189/`。该原件存在一个后处理输入字段假设：读取 `action_id`，而实际记录字段为 `action`。因此 `launchers/v189_*/` 保留修订版 `0b2b6f...6a05`，只增加字段兼容；它对原始输入重算的 `analysis.json` 与正式归档 SHA `eefa99...96a78` 完全一致。

因此，v187 闭环入口现在达到字节级历史复原；v189 同时具备“字节级历史分析器”和“可对实际记录运行的披露修订版”。不能使用有输入字段缺陷的正式原件直接声称复算成功，必须使用修订版并引用 amendment。机器可读对应关系见 `code_provenance.json`。

## 原始远程资产恢复

2026-08-31 在新远程机直接核验了原始目录，而不是从 HF 反向恢复：

- v182 训练缓存：125,390,599,091 bytes、6,607 个文件、5,877 个 `.pt`；teacher labels、collection report、cache audit 均命中既有 SHA；
- v187 主实验 132 个视频、坐标组 66 个视频；
- v189 七个新增对照 462 个视频；
- v191 三条件 960 个视频；
- v182 三个 final adapter、三个 source adapter 和 v132 task adapter 全部命中发布 SHA。

远程恢复索引位于 `runtime/publication/recovery_v182_v191_20260831`，大资产使用符号链接指向原始运行目录，代码使用独立副本；本地机器可读镜像为 `AUTHENTICITY_RECOVERY_MANIFEST.json`。

## 有意不发布的资产

- HM3D/HM3D-Semantics GLB、navmesh 和 ObjectNav-v2 episode；
- MTU3D、Sonata/PTv3、ZPlusM、MVSplat、FastSAM 的公开或上游权重；
- v177 约 117 GB、可由发布采集代码和 licensed HM3D 再生的中间点记忆缓存。该缓存未丢失，只是不进入 Git/HF 和本地交付。

发布了 v177 的 teacher labels、selection、采集报告、缓存审计和质量字段契约，因此数据划分、标签时序与训练来源仍可审查。

## 论文复现建议

论文中应同时引用 Git commit、HF revision、`release_manifest.json` 与 HF `SHA256SUMS`。不要只引用“v187/v191”目录名，也不要把 v182 的离线 Ground/Joint 当作 Habitat SR/SPL。
