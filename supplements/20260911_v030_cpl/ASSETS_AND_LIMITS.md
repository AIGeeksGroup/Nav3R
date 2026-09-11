# 资产状态与复现边界

## 2026-09-11 发布状态

**最终采用精简发布，详见 `RELEASE_SCOPE.md`。视频及大特征缓存不再上传，训练标签和缓存哈希保留；后续回执反映实际状态。以下大包体积和额度错误是历史过程记录。**

更新：用户随后要求先撤回本次第一个分片。已在HF main仅删除 `archives/table_iv_full983_and_figure4_mechanism66/part-0000.tar`；删除前后逐文件元数据比较确认其他文件无新增、删除或修改。本次新目录当前没有已发布文件，远程归档保留。见 `provenance/rollback_first_shard_receipt.json`。下段为撤回之前的上传经过，不代表当前仍保留该分片。后续已取消视频上传；精简数据范围尚待确认。

代码、配置、论文原件、来源清单和轻量复算结果在本 GitHub 补充目录。**HF 数据上传尚未完成：私有仓库存储配额已满，第二个归档提交被拒绝。** 已完成分片及固定 revision 见 `provenance/HF_RELEASE_STATUS.json`。这份回执不是全部上传成功证明；在状态变为 `verified` 前，不要运行全量资产恢复或宣称同事已经能从 Hub 独立复算全部数字。

远程已准备的数据归档约133.23 GiB（不含随后补充的作图输入），按表III、表IV/图4、诊断、训练缓存、定性视频分组。相同 SHA 的旧 HF 文件复用，不重复上传；归档 manifest 为每个文件保存来源、大小、SHA256与归档成员。失败尝试作为 provenance 保留，但不是有效统计样本。

用户已要求不再处理旧机。没有改变任何仓库可见性、删除历史资产或替换实验模型。补齐额度后可复用已经成功的分片续传。

## 已在 HF 验证的权重

以下路径均相对于模型仓库 `AIGeeksGroup/Nav3R`，核查固定 revision 为 `ad2226d69f940d834e1d33f5f6d028be040d5824`。详细仓库文件元数据在 `provenance/remote_hf_audit.json`。

|用途|HF 路径|SHA256|
|---|---|---|
|六通道 ZPlusM|`nav3r/model_mvsplat_prior_zplusm.safetensors`|`68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1`|
|在线 v182 seed123|`experiments/objectnav_v182_v187_v189_v191/v182_offline/final_seed123/best_adapter_v182.pt`|`39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b`|
|v182 source123|`experiments/objectnav_v182_v187_v189_v191/v182_offline/source_seed123/best_source_v182.pt`|`9a9dcf098d71701ba4baf543d29edd239ebe753f199735714906cded33f47baf`|
|共享 v132 task adapter|`experiments/objectnav_v182_v187_v189_v191/v182_offline/task_adapter_v132/best_objectnav_task_adapter.pt`|`ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45`|

seed42/777 的 v182 final 权重也在旧目录，不能替换正式在线 seed123 后仍声称精确复现原结果。先用元数据核对真实文件路径，再下载；不要依据相似文件名选模型。

## 明确未备齐/不重新分发的项目

- **五通道 Binary 重建基线**：预期 SHA `a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed`，新机、本地 Nav3R 和当前 HF 资产核查未找到。`nav3r/model_mvsplat_prior.safetensors` 的 SHA 不同，不能作为替代。表II可从保存的逐序列测量复算，但五通道原模型推理不能声称已可从头重跑。
- 63场景重建训练/测试原始集及完整中间训练状态不在本次已确认备份范围。旧机不再纳入处理。
- HM3D 场景、官方 ObjectNav-v2 episodes、公开 MTU3D stage1/stage2-OVON、Sonata/PTv3、FastSAM、文本编码器缓存等需按各自许可自行获取。不要将本补充包理解为这些第三方资源的重新授权。
- MVSplat `re10k.ckpt` 预期 SHA `83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a`，不在已确认 HF 文件中；本地有该公开依赖。在线虽不执行 MVSplat，但历史启动器仍传入路径，配置检查可能要求它存在。
- 本次没有重新运行 GPU 训练或闭环导航。新验证是已有原始记录的 CPU 复算，不能代替一次全新硬件环境的模型推理复现。

## 证据可以支持到哪里

`provenance/verification.json` 对应新机原始记录的表II/III/IV、图4与E1/E2数值复算。E1/E2机制计数仍引用原诊断分析，不把引用计数冒充本次逐动作重新推导。图表生成输入单独整理在远程，数值统计不依赖视频观感。

验证场景曾参与开发，部署只用一个选定种子，已有结论不等同于全新盲测或跨种子上线证明。SR@0.25 使用显式 STOP；旧端点口径只作补充。PTv3-zero 的同状态 logits 恒等和独立闭环轨迹恒等是不同命题。
