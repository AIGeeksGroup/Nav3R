#!/bin/bash
# build-readout code-path tests on the R1 smoke run with the OLD-placeholder components (results meaningless).
# GPU 5 only (PTv3 / torch, no habitat).  Writes only tests_out/ of this package.
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
K=$R/publication/bare_redo_und_readout_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
SMOKE=${SMOKE:-$R/publication/bare_redo_und_route_20261007_r1/smoke_runs/smoke64_g6_lead1}
C=$K/components_OLD_PLACEHOLDER.json
T=$K/tests_out/${TAG:?set TAG (output sub-directory of tests_out)}; [ -e $T ] && { echo "$T exists"; exit 3; }; mkdir -p $T
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $K
st() { echo "$(date -u +%FT%TZ) $*" | tee -a $T/smoke_tests.log; }
st "start"
CUDA_VISIBLE_DEVICES= $PY tests/test_cpu_v1.py $T > $T/test_cpu.log 2>&1; st "cpu tests exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r4_proposal_replay_v1.py --components $C --runs $SMOKE --out $T/smoke_r4 > $T/smoke_r4.log 2>&1; st "R4 exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r4_proposal_replay_v1.py --components $C --runs $SMOKE --out $T/smoke_r4_rerun > $T/smoke_r4_rerun.log 2>&1; st "R4 rerun exit $?"
CUDA_VISIBLE_DEVICES= $PY tests/compare_r4_reruns_v1.py $T/smoke_r4 $T/smoke_r4_rerun $T/r4_rerun_compare.json > $T/r4_rerun_compare.log 2>&1; st "R4 rerun compare exit $?"
CUDA_VISIBLE_DEVICES=5 $PY r5_aligned_readout_v1.py --components $C --r4 $T/smoke_r4 --runs $SMOKE --out $T/smoke_r5 > $T/smoke_r5.log 2>&1; st "R5 exit $?"
CUDA_VISIBLE_DEVICES= $PY tests/test_r5_negctl_v1.py $C $T/smoke_r4 $SMOKE $T/r5_negctl.json > $T/r5_negctl.log 2>&1; st "R5 negative controls exit $?"
CUDA_VISIBLE_DEVICES= $PY r6_stats_v1.py --r5 $T/smoke_r5 --r4 $T/smoke_r4 --runs $SMOKE --out $T/smoke_r6_gate > $T/smoke_r6_gate.log 2>&1; st "R6 (gates, expect exit 1 = GATE_FAILED) exit $?"
CUDA_VISIBLE_DEVICES= $PY r6_stats_v1.py --r5 $T/smoke_r5 --r4 $T/smoke_r4 --runs $SMOKE --out $T/smoke_r6_diag --diagnostic > $T/smoke_r6_diag.log 2>&1; st "R6 --diagnostic exit $?"
st "done"
