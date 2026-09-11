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
- HF 上传前对 2,258 个文件生成 `SHA256SUMS` 并逐文件复算通过；三种子和任务 adapter 的独立 SHA 记录在 `release_manifest.json`。
- v187/v189/v191 的 provenance 均引用 v182 seed123 final adapter，SHA 为 `39650e...b437b`。
- v189 当前分析器对原始输入回放，生成的 `analysis.json` 与正式归档结果 SHA256 完全相同：`eefa99...96a78`。

## Hugging Face 在线验收

2026-08-24 对 Hub revision `ad2226d69f940d834e1d33f5f6d028be040d5824` 完成在线树审计：2,266 个文件、13,920,164,321 bytes；其中 1,620 个 MP4（v187 198、v189 462、v191 960）。1,716 个 LFS 文件按 SHA256 与远程发布源逐项一致，550 个普通 Git blob 按 Git SHA-1 逐项一致，错误数为 0。机器可读结果见 `hf_online_audit_20260824.json`。

该 HF 仓库在审计时为 `private=true, gated=false`：获授权账户可以下载，匿名复现仍需仓库管理员将其公开。

## 历史源码边界

正式预注册保留了运行当时的每个源码 SHA。除下面两项外，发布快照与预注册逐字节一致：

- `run_mtu3d_objectnav_ab.py`：运行时旧 SHA 为 `17ad9d...e288`；远程现存文件是后来增加 VLN-CE 分支的兼容超集，SHA 为 `da4298...e6cf`。ObjectNav worker、在线状态机、底层 launcher 和审计脚本仍逐字节一致。
- v189 analyzer：运行时旧 SHA 为 `cd29d8...386d`；现存文件是增加诊断输出后的版本，SHA 为 `0b2b6f...6a05`。对正式原始数据的回放输出与归档 `analysis.json` 逐字节相同。

这两项不能描述为“历史源文件逐字节复原”。机器可读对应关系见 `code_provenance.json`。它们不妨碍指标复算；闭环重跑属于功能复现而非旧入口的字节级复现。

## 有意不发布的资产

- HM3D/HM3D-Semantics GLB、navmesh 和 ObjectNav-v2 episode；
- MTU3D、Sonata/PTv3、ZPlusM、MVSplat、FastSAM 的公开或上游权重；
- v177 约 117 GB、可由发布采集代码和 licensed HM3D 再生的中间点记忆缓存。

发布了 v177 的 teacher labels、selection、采集报告、缓存审计和质量字段契约，因此数据划分、标签时序与训练来源仍可审查。

## 论文复现建议

论文中应同时引用 Git commit、HF revision、`release_manifest.json` 与 HF `SHA256SUMS`。不要只引用“v187/v191”目录名，也不要把 v182 的离线 Ground/Joint 当作 Habitat SR/SPL。
