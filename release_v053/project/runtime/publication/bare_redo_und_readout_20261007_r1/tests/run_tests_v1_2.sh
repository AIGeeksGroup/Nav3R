#!/bin/bash
# build-readout v1.2 code-path tests (2026-10-08).  Existing production R4 v1.1 rows (read-only) + the add-on on TWO route runs
# (chunk0020 repaired, chunk0024 v1_1-validated), TEST overlay (theta_q 0.6, persist 2; status not FINAL -> DIAGNOSTIC only).
# GPU 5 only for the add-on / identity head.  Writes only tests_out/$TAG.  Endpoint-like numbers stay in tests_out.
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
K=$R/publication/bare_redo_und_readout_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
C=$K/components.json; E1=$K/components_e1p1_TEST_PLACEHOLDER.json
RUNS=${RUNS:-"$R/publication/bare_redo_und_route_20261007_r1/runs/und_route_chunk00[24][04]_g7"}   # chunk0020 (repaired, val-36), chunk0024 (v1_1, val-36), chunk0040 / chunk0044 (E7X)
T=$K/tests_out/${TAG:?set TAG}; [ -e $T ] && { echo "$T exists"; exit 3; }; mkdir -p $T
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $K
st() { echo "$(date -u +%FT%TZ) $*" | tee -a $T/tests_v1_2.log; }
st start
CUDA_VISIBLE_DEVICES= $PY tests/test_e1p1_v1_2.py $T/test_e1p1.json > $T/test_e1p1.log 2>&1; st "E1/E2 unit tests exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r4_prev_decision_v1_2.py --components $C --r4 runs/r4_v1_1 --runs "$RUNS" --out $T/r4prev > $T/r4prev.log 2>&1; st "add-on exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r5_aligned_readout_v1_2.py --components $C --e1p1 $E1 --r4 runs/r4_v1_1 --runs "$RUNS" --out $T/r5_noprev > $T/r5_noprev.log 2>&1; st "R5 persist 2 without --r4-prev (expect exit 1) exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r5_aligned_readout_v1_2.py --components $C --e1p1 $E1 --r4 runs/r4_v1_1 --r4-prev $T/r4prev --runs "$RUNS" --out $T/r5 > $T/r5.log 2>&1; st "R5 v1.2 exit $?"
CUDA_VISIBLE_DEVICES= $PY tests/compare_r5_v11_v12.py runs/r5_v1_1/readout_rows.jsonl $T/r5/readout_rows.jsonl $T/r5_regression.json > $T/r5_regression.log 2>&1; st "R5 v1.1-field regression exit $?"
CUDA_VISIBLE_DEVICES= $PY r6_stats_v1_2.py --r5 $T/r5 --r4 runs/r4_v1_1 --runs "$RUNS" --out $T/r6_gate > $T/r6_gate.log 2>&1; st "R6 v1.2 (expect exit 1 = GATE_FAILED) exit $?"
CUDA_VISIBLE_DEVICES= $PY r6_stats_v1_2.py --r5 $T/r5 --r4 runs/r4_v1_1 --runs "$RUNS" --out $T/r6_diag --diagnostic > $T/r6_diag.log 2>&1; st "R6 v1.2 --diagnostic exit $?"
st done
