# PR #2 替代提交：ZPlusM—CorrectNav 历史集成复现包

原 [PR #2](https://github.com/AIGeeksGroup/Nav3R/pull/2) 已由用户关闭。本目录基于最新main重新提交其历史集成代码、报告、依赖和配置，**不覆盖main当前主代码或此前补充目录**。

来源：`agent/publish-zplusm-correctnav-integration`，commit `a1a04ec94fb1a58bddf84f075e29b1d0de73eec1`，包含原集成提交及随后CI依赖修订。完整来源树的1109个文件（约21.66MiB）保存在 `snapshot/`，每个文件的SHA与Git blob见 `SOURCE_MANIFEST.json`。

入口：[历史总说明](snapshot/README.md)、[验证记录](snapshot/VALIDATION.md)、[历史报告](snapshot/reports/)。在 `snapshot/` 根下按原相对路径使用；保留原许可证和外部权重要求。内嵌 `.github/workflows` 仅作历史档案，不会作为仓库根工作流执行。

保留完整小体积源码上下文，是为了让历史脚本的导入与相对路径自洽；其中 `20260723` 与PR #1替代包存在历史重叠，但位于不同快照，不会重复覆盖main中的同一路径。

本快照是当时的CorrectNav集成路线，不是后来v182候选局部layer3→layer4路线，也不是当前v030论文的唯一推荐入口。请用 [v030补充](../../supplements/20260911_v030_cpl/) 核验最新论文数字及STOP口径。

本次只确认发布来源、文件字节与增量边界，不把历史报告当作新一次训练/在线实验验收。模型、训练数据和视频未在Git中补传；五通道Binary缺失及旧机不纳入处理的边界仍保持。仅提交PR，不自动合并、不删除历史分支。
