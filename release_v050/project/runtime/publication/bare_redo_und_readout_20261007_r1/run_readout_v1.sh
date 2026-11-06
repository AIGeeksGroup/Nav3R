#!/bin/bash
# build-readout production chain (NOT launched by build-readout).  Preconditions: the R1 route capture is complete
# (scheduler_status complete, >= 175/180), R2 labels + R3 GT clouds validated (a GT exporter whose clouds carry semantics:
# gt_cloud_v2_1 or later), components.json filled from the redo packages with status FINAL, and the prereg frozen (sha).
# GPU 5 only (pure PTv3 / torch).  Stages:  STAGE=r4|r5|r6 ./run_readout_v1.sh
#   r4: NSH proposal-replay shards on GPU 5 (each ~2 GiB)            -> runs/r4/rows_shardKK.jsonl
#   r5: aligned read-out + state-match asserts (aborts on any fail)  -> runs/r5/{readout_rows.jsonl,r5_summary.json}
#   r6: statistics + Chinese report (refuses endpoints if a gate fails) -> runs/r6/{r6_results.json,REPORT_UND_READOUT_ZH.md}
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
K=$R/publication/bare_redo_und_readout_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
C=${COMPONENTS:-$K/components.json}
RUNS=${RUNS:-$R/publication/bare_redo_und_route_20261007_r1/runs/*_chunk*}
GTSUB=${GT_SUBDIR:-}          # empty = auto-detect the single gt_clouds* dir per run (set explicitly if a run holds several)
NSH=${NSH:-4}
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $K; mkdir -p runs logs
GTARG=(); [ -n "$GTSUB" ] && GTARG=(--gt-subdir "$GTSUB")
case "${STAGE:?set STAGE}" in
  r4) for k in $(seq 0 $((NSH-1))); do
        CUDA_VISIBLE_DEVICES=5 $PY r4_proposal_replay_v1.py --components $C --runs "$RUNS" "${GTARG[@]}" --out runs/r4 --shard $k --nshards $NSH > logs/r4_shard$k.log 2>&1 &
      done; wait ;;
  r5) CUDA_VISIBLE_DEVICES=5 $PY r5_aligned_readout_v1.py --components $C --r4 runs/r4 --runs "$RUNS" "${GTARG[@]}" --out runs/r5 > logs/r5.log 2>&1 ;;
  r6) CUDA_VISIBLE_DEVICES= $PY r6_stats_v1.py --r5 runs/r5 --r4 runs/r4 --runs "$RUNS" "${GTARG[@]}" --out runs/r6 > logs/r6.log 2>&1 ;;
  *) echo "unknown STAGE"; exit 2 ;;
esac
