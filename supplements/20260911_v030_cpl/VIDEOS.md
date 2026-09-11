# 视频与回放说明

## 原始 simulation 视频

- 表IV对应983个身份×baseline/correct两组，共1966条原始 simulation 视频。按 `source_manifest` 的有效运行路径定位，不能把失败尝试也当有效样本。
- 表III是320身份×三组；图4是相同66身份×10条件，其中 baseline/correct 与表IV重叠。不同统计表引用同一个回合，不意味着又跑了一条独立轨迹。
- 视频保留原实验的RGB-D组合、抽样间隔与生成逻辑，不拿后生成的平滑视频替换实验原件。
- 原1966视频的验收包含元数据和抽样帧检查，不应描述为全部帧都解码。资源限制引发的早期视频审计失败和后续串行恢复审计均保留。

## 额外定性展示：5个成功 correct case × 4

远程组 `qualitative_replays`，原根目录 `runtime/objectnav_five_success_clean_videos_20260907_r1`，共20个视频，每个case分别是：重建点云、ego RGB、BEV、depth。H.264、30fps，无叠加文字和边框，点云视频不包含RGB子视图。这20个展示视频有逐帧解码审计。

这些是事后选择的成功展示案例，不能作为随机抽样成功率证据。回放使用原动作/状态记录；插值帧只用于显示连续运动，不进入模型、不产生新的导航决策，也不改变原SR/SPL。保存的回放核验覆盖状态/动作与部分重建统计，不能声称所有历史帧原本都有可比较的逐像素或逐点SHA。

论文图3是真实案例的可视化，不是模型attention可视化。作图输入在 `paper_figure_sources` 中；代码在 `components/figure_sources/`。HF容量阻塞解除并完成最终manifest发布之前，不保证上述全部视频已在Hub可下载。
