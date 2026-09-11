# V182 / V187 / V189 / V191 恢复索引

## 本地复现包

`objectnav_v182_v187_v189_v191_repro_bundle/`

关键文件：

- `AUTHENTICITY_RECOVERY_MANIFEST.json`：远程原始数据、权重、代码和视频审计；
- `ORIGINAL_ANALYSIS_REPLAY_AUDIT.json`：V187/V189/V191 正式结果的字节级回放审计；
- `code_provenance.json`：正式源码 SHA、恢复原件和 V189 后处理修订边界；
- `historical_sources/v187/`：恢复的 V187 正式入口；
- `historical_sources/v189/`：恢复的 V189 正式分析器；
- `verify_release.py`：轻量复现包和可选 HF 下载包验收。

## 完整中文报告

`../reports/V182_V187_V189_V191真实性与可复现资产恢复报告_20260831.md`

## 新远程机恢复索引

```text
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/
physbench_nav3r_objectnav_20260814/runtime/publication/
recovery_v182_v191_20260831/
```

大资产保持在远程原始目录，不下载到本机；恢复目录以符号链接索引原始训练缓存、原始在线运行目录和 HF 发布源。
