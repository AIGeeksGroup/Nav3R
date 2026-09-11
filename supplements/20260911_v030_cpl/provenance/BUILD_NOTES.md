# 发布快照的文件边界

`source_copy_manifest.json` 与 `figure_code_copy_manifest.json` 是初次复制来源记录，不是最终交付文件清单。最终清单是 `code_file_manifest.json`，可运行 `tools/verify_code.py` 核验。

最终整理时，`components/figure_sources` 下历次作图草稿的SVG/PDF输出移到本地打包工作区保留，不随Git重复发布。最终论文图和PDF在 `paper/v030`，作图脚本/配置/来源记录保留。没有修改或删除原实验目录。

本目录禁用Git换行归一化，以保持冻结文件原始字节及SHA。平台路径映射只允许在独立运行副本中进行。

pytest运行缓存和内部`.io.md`审阅会话日志不属于交付物，遵守原忽略规则，不纳入最终文件哈希清单。
