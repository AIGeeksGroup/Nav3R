# Proposed Figure 3 caption / 图3拟用图注

**Admitted 3D memory supports a frozen navigation policy through local readout and same-state arbitration.** (a) Real RGB observations and the admitted reconstruction show one HM3D ObjectNav episode (scene mL8ThkuaVTM; goal: chair). The map accepted through action step 42 is reused at step 43. (b) Recorded object candidate #24 anchors spherical neighborhoods with radius/token capacities of 0.5 m/32, 1.5 m/20, and 3.0 m/12; the rings show their horizontal sections. Geometry, quality, and object-only semantics guide keys, while PTv3 supplies values. (c) A gated residual enters between frozen layers 3 and 4. Same-state arbitration selects point-informed or frozen Ground outputs; Decision remains frozen. The recorded early guard retains frozen Ground at this step. RGB and geometry come from an audited action replay; network blocks depict the interface.

**已接纳三维记忆通过局部读取与同状态仲裁支持冻结的导航策略。** (a) 同一 HM3D ObjectNav 回合中的真实 RGB 观测与已接纳重建（场景 mL8ThkuaVTM；目标：椅子）。截至动作步42的已接纳地图在第43步复用。(b) 记录中的物体候选项 #24 为球形邻域提供中心，半径/令牌容量分别为0.5 m/32、1.5 m/20和3.0 m/12；圆环表示邻域的水平截面。几何、质量及仅用于物体候选的语义引导键，PTv3提供值。(c) 门控残差在冻结的第3层与第4层之间注入。同状态仲裁器选择点云或冻结 Ground 输出，Decision 保持冻结。所示步骤的早期保护保留冻结 Ground。RGB与几何来自已核验的动作回放，网络模块表示接口机制。

## Source and interpretation notes — not part of the proposed caption

- Scene `mL8ThkuaVTM`, episode `0`, goal `chair`; identity `7c888a189a2e72cae617cd6ef35e2544f51bb0847ebf9f79f500ff901068792a`.
- RGB: full portrait frames at primitive-action indices 35 and 42. Pixel values are unchanged. Neither frame comes after the admitted map.
- Map: `clouds/0042.npz`, all 114,727 accepted reconstructed XYZ/RGB points. This is the learned, metrically calibrated reconstruction from the audited action replay, not the simulator mesh.
- Candidate: `source_record.json → decision_trace[step=43] → details.candidate_locs_habitat_world_xyz[24]`; the real-object mask is true. World coordinates are `(6.157554626464844, 1.0400168895721436, -2.2768661975860596)` metres.
- Candidate #24 is a recorded object candidate used to illustrate local readout. It is **not** the selected execution waypoint at this step; the policy is in the early forced-frontier stage. No local point is moved to a prettier location.
- Local inset: every accepted raw reconstructed point within 3 m of candidate #24, 82,467 points in total. The cumulative counts within 0.5/1.5/3.0 m are 5,991/38,807/82,467. These are raw support counts for choosing the illustration, not PTv3 token counts, attention weights, or performance results.
- Both point-cloud views use yaw 45° and pitch 30°. Rings and the candidate markers use the exact corresponding projection. All source points fit within the rendered bounds; there is no hole filling, point replication, mesh substitution, or generated scene imagery.
- Arbiter record: decision index 2, `early_forced_frontier=true`, `accept_point_branch=false`, `decision_logits_exact_frozen_baseline=true`. Panel (c) shows the general interface and explicitly labels the observed early guard; its arrows are not an activation or successful-action trace.
- This qualitative example comes from the available audited success replays. It does not establish an aggregate benefit or a same-state rescue. Historical raw depth/cloud hashes were not saved; the available audit verifies trajectory, recorded depth statistics, and reconstruction telemetry, rather than bitwise identity to historical clouds.

The caption is a standalone proposal. Neither manuscript nor its current caption has been edited.
