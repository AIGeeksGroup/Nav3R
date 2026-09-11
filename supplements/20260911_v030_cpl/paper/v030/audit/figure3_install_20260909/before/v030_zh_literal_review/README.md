# Nav3R v030 中文审阅版

**2026-09-08最新覆盖更新：** 参考四篇已发表ICRA论文优化图4，修复竖线遮挡，精简分组底色，统一数值对齐，增加点形区分及图形图例。仅修改英文第7页、中文第6页的图4及图注；44个数值和点位保持不变。详见 [图4优化与参考说明](../v030/FIGURE4_IMPROVEMENTS_20260908.md)。

**同日较早更新：** 图4及机制正文已同步采用STOP必需口径。PTv3-zero的StopSR为36.36%、StopSPL为8.72%；相关配对区间和解释一并更新。详见 [STOP覆盖说明](../v030/STOP_UPDATE_20260908.md)。

[中文PDF](root_zh_literal.pdf) 共7页，包括参考文献；[英文投稿稿](../v030/root.pdf) 共8页。本版与英文同步修订正文、图3、图4、指标命名及参考文献。中英文的引用编号可能因首次引用顺序不同而不同，引用键及实际文献对应。

完整的逐页修改说明见 [v030修改清单](../v030/CHANGES_v030.md)；论证、实现及数据核对记录位于相邻英文目录。

在此目录运行 `tectonic -X compile root_zh_literal.tex`。需要 Times New Roman、SimSun 与 Microsoft YaHei 字体。模板、字号和页边距沿用v029。独立重编译与最终7页的文字、逐页渲染像素一致。

源码压缩包位于 `../Nav3R_v030_bilingual_sources.zip`。保留两个语言目录的相邻结构。图3、图4的原生SVG/PDF位于 `figures/`，共同生成脚本位于 `../v030/figure_source/draw_figures.py`。
