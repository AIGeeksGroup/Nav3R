# Lessons Learned

- 旧 `success_025m` 与严格 STOP-aware SR 必须分别命名；相近数值不能替代定义审计。
- 点云 token 进入 MTU3D 并不自动保证在线增益；状态提交和保守仲裁会决定离线信号是否破坏闭环强基线。
- 正确点云、PTv3-zero、坐标打乱、raw RGB-D 和 wrong-scene 应使用相同 identity 配对，否则无法建立因果链。
- 质量门控失败必须 fail-closed。对 48/66 做 complete-case 分析会产生不可接受的选择偏差。
- 版本发布时需要同时冻结源码 SHA、selection、适配器 SHA、任务头 SHA、指标定义和大资产 inventory。
