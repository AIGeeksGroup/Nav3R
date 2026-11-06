#!/bin/bash
# build-readout production chain v1.3 (v1.2 read-out: primary = raw MTU3D + P1 vs raw MTU3D; R4 v1.1 rows reused + the
# previous-decision add-on for persist 2; label / GT dirs resolved per run from the newest validated completion file) (NOT launched by build-readout).  Preconditions: the R1 route capture is complete
# (scheduler_status complete, >= 175/180), R2 labels + R3 GT clouds validated (a GT exporter whose clouds carry semantics:
# gt_cloud_v2_1 or later), components.json filled from the redo packages with status FINAL, and the prereg frozen (sha).
# GPU 5 only (pure PTv3 / torch).  Stages:  STAGE=r4|r5|r6 ./run_readout_v1.sh
#   r4:      (unchanged, already run) R4 v1.1 shards                 -> runs/r4_v1_1/rows_shardKK.jsonl
#   r4prev:  NSH add-on shards on GPU 5 (each ~2 GiB)                 -> runs/r4prev_v1_2/prev_shardKK.jsonl
#   r5:      v1.2 read-out + asserts A1-A11 (aborts on any fail)      -> runs/r5_v1_2/{readout_rows.jsonl,r5_summary.json}
#   r6:      v1.2 statistics + Chinese report                         -> runs/r6_v1_2/{r6_results.json,REPORT_UND_READOUT_ZH.md}
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
K=$R/publication/bare_redo_und_readout_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
C=${COMPONENTS:-$K/components.json}
E1=${E1P1:-$K/components_e1p1.json}
RUNS=${RUNS:-$R/publication/bare_redo_und_route_20261007_r1/runs/*_chunk*}
NSH=${NSH:-4}
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $K; mkdir -p runs logs
case "${STAGE:?set STAGE}" in
  r4prev) for k in $(seq 0 $((NSH-1))); do
        CUDA_VISIBLE_DEVICES=5 $PY r4_prev_decision_v1_2.py --components $C --r4 runs/r4_v1_1 --runs "$RUNS" --out runs/r4prev_v1_2 --shard $k --nshards $NSH > logs/r4prev_v12_shard$k.log 2>&1 &
      done; wait ;;
  r5) CUDA_VISIBLE_DEVICES=5 $PY r5_aligned_readout_v1_2.py --components $C --e1p1 $E1 --r4 runs/r4_v1_1 --r4-prev runs/r4prev_v1_2 --runs "$RUNS" --out runs/r5_v1_2 > logs/r5v12.log 2>&1 \
      && CUDA_VISIBLE_DEVICES= $PY tests/compare_r5_v11_v12.py runs/r5_v1_1/readout_rows.jsonl runs/r5_v1_2/readout_rows.jsonl runs/r5_v1_2/regression_vs_r5_v1_1.json > logs/r5v12_regression.log 2>&1 ;;
  r6) CUDA_VISIBLE_DEVICES= $PY r6_stats_v1_2.py --r5 runs/r5_v1_2 --r4 runs/r4_v1_1 --runs "$RUNS" --out runs/r6_v1_2 > logs/r6v12.log 2>&1 ;;
  *) echo "unknown STAGE (r4prev|r5|r6)"; exit 2 ;;
esac
