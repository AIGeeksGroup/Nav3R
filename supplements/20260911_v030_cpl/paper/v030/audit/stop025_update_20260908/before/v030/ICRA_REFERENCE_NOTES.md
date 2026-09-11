# v030：近年 ICRA 优秀论文的参考与落实

核对日期：2026-09-08。参考对象的获奖身份来自会议官网；具体阅读使用作者公开的 arXiv 版本，可能与正式终稿存在措辞或附录差异。下述是对写作方法的归纳，不是引用其结论为 Nav3R 背书，也不复制其图稿。

| 参考论文及依据 | 具体阅读位置 | 对 v030 的落实 |
|---|---|---|
| **NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration**。[ICRA 2024 最佳会议论文名单](https://2024.ieee-icra.org/awards-and-finalists/)、[作者论文](https://arxiv.org/pdf/2310.07896) | 引言的统一策略问题；III–IV 的输入、条件变量与模型定义；V 的三个评估问题；Fig. 2–5 与 Table II–III | 保持一个核心问题：同一 RGB–D 经重建后能否成为更有用的决策记忆。图4按参考系统、几何/内容、对象语义和当前场景证据组织，使每组对照对应一个解释问题。实验数量不是行文主线。 |
| **MAC-VO: Metrics-aware Covariance for Learning-based Stereo Visual Odometry**。[ICRA 2025 最佳会议论文/机器人感知奖公告](https://2025.ieee-icra.org/announcements/ieee-robotics-and-automation-society-ras-announces-award-winning-papers-and-demonstrations-at-the-ieee-international-conference-on-robotics-and-automation-icra/)、[作者论文](https://arxiv.org/pdf/2409.09479) | III-A–D：不确定性如何参与点选择、三维协方差与优化；Fig. 2–5；评估定义与结论的使用范围 | 图3从地图提交一直画到策略消费的位置，区分值内容、注意力引导与冻结旁路。补齐门控结构、训练目标和指标定义，让模块、符号和实际作用可核对。 |
| **Marginalizing and Conditioning Gaussians onto Linear Approximations of Smooth Manifolds with Applications in Robotics**。[ICRA 2025 最佳会议论文公告](https://2025.ieee-icra.org/announcements/ieee-robotics-and-automation-society-ras-announces-award-winning-papers-and-demonstrations-at-the-ieee-international-conference-on-robotics-and-automation-icra/)、[作者论文](https://arxiv.org/pdf/2409.09871) | III–V：已知特殊情形、一般表达式、分步推导与近似条件；Fig. 1；VI 的应用验证 | 将“精确回退”的断言写成简短可检查的推导：无偏置值/融合/残差路径产生零残差，保持第3层状态；或由仲裁式直接选冻结 logits。明确这只是同状态结论，不添加轨迹安全定理。 |
| **VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation**。[ICRA 2024 认知机器人最佳论文名单](https://2024.ieee-icra.org/awards-and-finalists/)、[作者论文](https://arxiv.org/pdf/2312.03275) | III 的任务定义；IV 的地图生成、更新及航点消费；Fig. 2–4；VI-B 的地图融合对照；真实部署说明 | 明确距离到官方目标视点、路径长度和成功口径。图3展示持久状态和读取路径，图4让对照目的可见。保留 Nav3R 自己的模拟器定位与航点选择边界，不借他人实机结果外推自身部署能力。 |

## 图表取舍

视觉样式以本论文已接受的图1、图2为直接依据：Times 系衬线文字、蓝色功能通道、桃色/绿色/紫色浅色块、细线和明确的特征层次。图3与图4仍使用可编辑的原生 SVG，PDF 保留嵌入字体和矢量标记。图4保留全部十个条件与三个复本均值，按实验含义分组而不按结果排序；每项指标保留自己的刻度、单位和精确值。

## 科学质量边界

本次修订强化了可复核性、估计对象的一致表达、论证范围和图文对应。它没有增加实机实验、多随机种子或独立训练的 Raw RGB–D 系统，不能把这些研究层面的证据缺口通过改写消除，也不能据此保证录用或奖项等级。主文继续明确已有验证场景开发接触、固定接口比较、同状态回退与轨迹保证的区别。
