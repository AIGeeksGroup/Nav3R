# Phase3am 可复现实现快照

本目录补齐了生成和验证 Phase3am 成果所需的关键实现、训练入口、固定数据清单
和相关测试。所有路径均保留原仓库相对结构，可将 `source_tree/` 中的内容覆盖到
Nav3R 仓库根目录后使用。

## 目录说明

- `source_tree/nav3r/`：MVSplat 提示构建、连续置信度、几何一致性和评测代码；
- `source_tree/stream3r/`：六通道输入、全局提示门和局部置信度融合实现；
- `source_tree/scripts/`：Phase3x 训练、checkpoint 选择、三种子复现、真实位姿
  验证和最终冻结流程；
- `source_tree/configs/`：训练、验证、测试和位姿校准场景清单；
- `SOURCE_SHA256SUMS`：本快照中全部文件的 SHA-256。

## 主训练入口

Phase3x 的核心固化脚本为：

```text
scripts/immutable/run_phase3x_ratio_preserved_global_f9dac87a.sh
```

三种子复现固化脚本为：

```text
scripts/immutable/run_phase3x_selected_multiseed_4c66f779.sh
```

训练配方完整运行 500 steps，每 50 steps 保存 checkpoint；先在 seed 42 的固定
验证集上选定 step 400，再固定同一步数验证 seed 123 和 seed 777。正式测试集
不参与 checkpoint 选择。

## 快照边界

本目录是 2026-07-24 从远程工作区提取的、与交付权重兼容的实现快照。训练产物
身份、正式指标和当时关键文件哈希以
`../evidence/frozen_reconstruction_candidate_phase3am.json` 及
`../evidence/source_provenance.json` 为准。后续实验加入但默认关闭的兼容分支
不会改变 `model/model_config.json` 所定义的 Phase3am 推理路径。

