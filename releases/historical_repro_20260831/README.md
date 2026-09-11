# 待补入 main 的历史复现材料（2026-09-12 分支审计）

本目录补齐此前只存在于发布分支、未通过PR进入main的历史实验代码。**只新增本目录，不替换当前主代码、根README、演示文件或v030补充目录；不改变任何实验结果。**

## 需要补提的分支为什么只用一个快照

以下分支按提交递进继承：

```text
agent/publish-ptv3-global-semantic-v2
  → agent/publish-v179-repro
    → agent/publish-v182-v191-repro
      → agent/publish-v182-v191-recovery-20260831
```

最新分支包含前三者的全部提交及恢复修订，故不重复提四个覆盖相同内容的PR。来源固定为 `b6c7b4f2e43927d68e9f1437cf8cc4a390d0b600`，`snapshot/` 的1832个文件从Git blob逐字节提取；SHA与模式记录在 `SOURCE_MANIFEST.json`。

直接合并旧分支会删除main里部分演示文件并替换根目录说明。本PR采用独立历史快照，保留自包含依赖路径，避免把旧架构和旧指标说明当作当前主入口。源码不作重写；历史 `.github/workflows` 位于快照内，**不会注册为根仓库的新工作流**。

## 按实验进入

|实验/版本|入口|
|---|---|
|global_semantic_v2_b64_noappend_confirmatory4，离线Ground +4.58pp|[历史总说明](snapshot/README.md)、[离线证据](snapshot/evidence/)|
|同一谱系的扩大离线实验|[expanded16](snapshot/eval/offline_confirmatory4_expanded16/)|
|v179冻结ObjectNav复测|[v179复现目录](snapshot/eval/objectnav_hm3d_v179/)|
|v182训练与v187/v189/v191冻结上线|[四版本复现目录](snapshot/eval/objectnav_v182_v187_v189_v191/)|
|后续真实性/路径/小样本恢复修订|[20260831恢复目录](snapshot/eval/objectnav_v182_v187_v189_v191_recovery_20260831/)|
|当前论文v030、CPL983、机制STOP重算|[已合入main的20260911补充目录](../../supplements/20260911_v030_cpl/)|

在 `snapshot/` 下运行历史脚本，以维持其相对路径。Windows建议使用Git长路径支持；真实训练/推理使用对应Linux依赖环境。权重、数据仍按原HF固定路径和哈希获取，本PR不重复上传权重或数据。

## 指标与验证边界

历史README中的“最终版”只指当时版本；历史 SR@0.25 包含不要求STOP的口径，不应替代论文v030的STOP-aware指标。全局分数残差与后来的候选局部layer3→layer4注入是两种架构，不得混为一谈。原文为溯源保留，当前结论以v030补充说明为准。

本次验证的是：完整来源树、每文件Git/SHA一致性、凭据/大权重排除、仅新增目录的提交边界。没有重新跑训练或导航，不将“PR材料齐全”表述成所有依赖和实验已在新机器再次验证通过。

## 不重复创建的PR

- [PR #3](https://github.com/AIGeeksGroup/Nav3R/pull/3)：20260911补充，已合入main。
- [PR #1](https://github.com/AIGeeksGroup/Nav3R/pull/1)：重建包，已经存在。
- [PR #2](https://github.com/AIGeeksGroup/Nav3R/pull/2)：重建/CorrectNav集成，已经存在；与PR #1有重叠，不能不经检查连续覆盖合并。
- `website`：独立展示网页分支，不属于本次缺失实验复现代码范围，不提PR。

本次只创建PR，不自动合并、不关闭旧PR、不删除或重写任何历史分支。
