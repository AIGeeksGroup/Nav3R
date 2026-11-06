#!/bin/bash
# Run inside the sandbox.  Re-run the two frozen analyses on the restored score files (CPU only).
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
PUB=$W/runtime/publication
P=$PUB/bare_active_osg_conf360_20261012_r1
A=$PUB/bare_active_und_abl_conf360_20261019_r1
D=$PUB/active_redesign_20261012
HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
T=$H/trial/active
t0=$(date +%s)
echo "### conf360 analysis"
$HPY -B $D/analyze_active_ref_v1.py $P/ref_scores_r1 $T/ANALYSIS_CONF360_RECOMPUTED.json --expect-pairs 360
echo "### exit $? seconds $(( $(date +%s)-t0 ))"
t0=$(date +%s)
echo "### und_abl analysis"
$HPY -B $A/analyze_und_abl_active_v1.py $A/ANALYSIS_UND_ABL_TRIAL_RECOMPUTED.json --expect-pairs 360
echo "### exit $? seconds $(( $(date +%s)-t0 ))"
cp -f $A/ANALYSIS_UND_ABL_TRIAL_RECOMPUTED.json $T/ 2>/dev/null
