# PR #1 替代提交：ZPlusM 重建历史复现包

原 [PR #1](https://github.com/AIGeeksGroup/Nav3R/pull/1) 已由用户关闭，本目录在最新main基础上重新提交其有效实验材料。**仅新增本目录，不修改主代码或旧发布目录。**

来源：`agent/add-zplusm-reconstruction-package`，commit `cbd71c0d06c1903349e8a8a81f95391dfca39648`。原PR新增内容为 `20260723/` 的84个文件，全部逐字节保存在 `snapshot/20260723/`，包括重建技术路线/结果报告、配置、权重获取说明、来源与统一评测脚本。文件SHA和原Git blob见 `SOURCE_MANIFEST.json`。

入口：[原复现说明](snapshot/20260723/README.md)、[权重说明](snapshot/20260723/WEIGHTS.md)。代码未重写，原依赖/权重仍需按许可获取。本次不上传任何模型或实验原始数据，也没有重新运行重建训练或评测。

这是2026年7月的历史快照，不应把当时“完整”“最佳”等表述解释为本次已再次逐项验收。尤其：五通道Binary基线SHA `a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed` 目前未找到，不以六通道ZPlusM权重替代。当前论文的最新结果和复现边界见 [v030补充](../../supplements/20260911_v030_cpl/)。

PR #2替代包包含其运行依赖所需的历史重建副本，两者在不同目录，互不覆盖。本次只创建替代PR，不自动合并、不删除原分支。
