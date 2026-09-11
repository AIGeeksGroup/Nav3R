# Nav3R v030 中文审阅版

[中文PDF](root_zh_literal.pdf) 共7页，包括参考文献；[英文投稿稿](../v030/root.pdf) 共8页。本版与英文同步修订正文、图3、图4、指标命名及参考文献。中英文的引用编号可能因首次引用顺序不同而不同，引用键及实际文献对应。

完整的逐页修改说明见 [v030修改清单](../v030/CHANGES_v030.md)；论证、实现及数据核对记录位于相邻英文目录。

在此目录运行 `tectonic -X compile root_zh_literal.tex`。需要 Times New Roman、SimSun 与 Microsoft YaHei 字体。模板、字号和页边距沿用v029。独立重编译与最终7页的文字、逐页渲染像素一致。

源码压缩包位于 `../Nav3R_v030_bilingual_sources.zip`。保留两个语言目录的相邻结构。图3、图4的原生SVG/PDF位于 `figures/`，共同生成脚本位于 `../v030/figure_source/draw_figures.py`。
