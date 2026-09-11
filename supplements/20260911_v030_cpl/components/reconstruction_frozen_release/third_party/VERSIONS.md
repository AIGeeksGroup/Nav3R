# 第三方代码版本与修改

| 组件 | 来源 | 固定版本 | 发布包处理 |
|---|---|---|---|
| MVSplat | <https://github.com/donydchen/mvsplat> | `01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01` | 源码快照随包保留，去除 `.git`、权重和缓存 |
| STream3R | <https://github.com/NIRVANALAN/STream3R> | `7bdca8cf7ec206ff8b08c0941ad8286d72087d4f` | 源码快照随包保留，去除 `.git`、权重和缓存 |
| CorrectNav | <https://github.com/owlet914/CorrectNav> | `f719e7fd77dd115572b9829ff4d43956b9c75467` | 不复制源码，由脚本获取并应用离线补丁 |
| Nav-R1（可选） | <https://github.com/AIGeeksGroup/Nav-R1> | `701f7cfbd05df224ee20fcdbc25c14345b00c851` | 不复制源码，仅保留兼容桥 |
| Habitat-Lab | <https://github.com/facebookresearch/habitat-lab> | `v0.3.1` | 由脚本获取 |
| Habitat-Sim | <https://github.com/facebookresearch/habitat-sim> | `0.3.3` | 通过 conda 安装 headless 包 |

## 本项目对第三方代码的改动

MVSplat 快照增加了数值稳定性处理：

- 将相机旋转矩阵投影回 SO(3)；
- 对无效旋转提供单位矩阵回退；
- 避免 `e3nn.matrix_to_angles` 因数值误差中断。

STream3R 的 Nav3R 训练改动集中在：

- 六通道输入；
- 连续置信度与局部提示融合；
- 相机/深度训练控制；
- 防遗忘正则和分组学习率调度。

CorrectNav 的补丁只影响离线部署：模板初始化时不再为无关 tokenizer 尝试
联网下载。

第三方代码的版权和使用条件以各自仓库内许可证为准。本仓库不重新许可这些
上游项目，也不分发它们的模型权重或数据。

