# GPU5历史故障与本轮使用范围核查

核查日期：2026-10-11。仅只读查看历史报告、远程代码、完成记录和GPU状态；本轮全量实验尚未启动。

## 结论

GPU5确有Habitat进程SIGABRT历史，不能因为当前空闲就恢复在这张卡上跑仿真。但本轮计划是读取已经保存的轨迹、点云和候选，运行Torch/PTv3编码与选点重放，不创建新的Habitat仿真器。因此可以沿用GPU5进行这类回放，先通过小量核查再进入全量。Habitat新仿真继续使用GPU4/6/7。

## 证据

- `reports/depthspin_rerun_20261006/README_DEPTHSPIN_RERUN_ZH.md`第6节：E1冒烟在GPU5发生SIGABRT，之后调度上限设为0，正式仿真只使用GPU4/6/7。
- `reports/paper_solidity_20260929/README_PLAN_STATUS_20260929.md`：7个技术失败分片中，2个OOM、5个GPU5 SIGABRT；后半程停止使用GPU5仿真。OOM与SIGABRT不可混称。
- `reports/redo_20261007/PLAN_REDO_ZH.md`：Habitat仅GPU4/6/7，纯PTv3/MLP可以GPU5。
- 远程原始`publication/bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py`明确是纯PTv3/Torch回放、不运行Habitat；执行路径从已保存记录读取输入并创建编码Runtime。
- 远程`bare_understanding_iou_e1p1_20261009_r1/replay_full_r1/rows_shard00.jsonl`：180回合，error=0、invalid=0、M0通过180/180；控制状态记载完整回放已结束。
- 远程`bare_understanding_candidate_split_e1p1_20261010_r1/replay_full_r1/rows_shard00.jsonl`：同样180回合，error=0、invalid=0、M0通过180/180。其历史blocked状态是验收/评分代码问题，不能据此认定GPU5仿真崩溃。
- 当前GPU5 UUID：`GPU-f9e5e27a-9cc3-499f-9225-8c0ca65399e3`，空闲81079MiB、利用率0%；可查询的易失性纠正/不可纠正ECC错误计数均0，无计算进程。

## 尚未查明与安全边界

历史证据确认进程异常与GPU5上的Habitat运行有关，但尚不能断言根因是显卡硬件、EGL/驱动或Habitat接口；本次不做会干扰实验的驱动重置、硬件压力测试或环境改动。ECC为0不等于所有软硬件故障均已排除。

当前计划不改导航权重、选择规则或历史结果；启动前必须核验新脚本不会额外启动Habitat。若以后需要新的仿真或渲染，必须另行分配GPU4/6/7，不能把本轮GPU5的纯编码运行当成Habitat安全证明。
