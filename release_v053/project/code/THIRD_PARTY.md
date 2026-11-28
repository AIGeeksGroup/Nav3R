# 第三方组件与版本

本仓库保留了完成重建到理解导航链路所需的源码快照，但不重新许可第三方项目，也不分发它们的权重和数据。

| 组件 | 上游 | 固定版本 | 本仓库处理 | 许可证 |
|---|---|---|---|---|
| MVSplat | https://github.com/donydchen/mvsplat | `01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01` | 源码快照，无权重 | MIT |
| STream3R | https://github.com/NIRVANALAN/STream3R | `7bdca8cf7ec206ff8b08c0941ad8286d72087d4f` | 源码快照，无权重 | S-Lab License 1.0，非商业 |
| PointTransformerV3 | https://github.com/Pointcept/PointTransformerV3 | `3229e9b7de1770c8ad17c316f8e349982de509f8` | 源码快照，无权重 | MIT |
| Sonata | https://github.com/facebookresearch/sonata | `18c09ff8d713494f78a8213792262b910977a65d` | 通过脚本获取源码，不含权重 | 以其上游许可证为准；权重 CC-BY-NC 4.0 |
| MTU3D | https://github.com/MTU3D/MTU3D | `c10335ce8effd881e481a5f669add7d040aec947` | 源码快照，无权重 | MIT |

Nav3R 的改动集中在 `nav3r/` 和 `scripts/`：已知相机重投影、尺度门、canonical multi-window 点云、确定性 PTv3 token 化、MTU3D 拼接、显式全局语义残差、严格冻结、非泄漏选模/校准和因果验收。

