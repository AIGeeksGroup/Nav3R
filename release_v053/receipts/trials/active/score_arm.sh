#!/bin/bash
# Run inside the sandbox.  Usage: score_arm.sh ARM   : frozen scorer on the trial run dir, then the side-by-side comparison.
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
PUB=$W/runtime/publication
HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
arm=$1; tag=${2:-trial_active_a}; idx=${3:-96,351}
case $arm in
  E1|e1p1) PK=$PUB/bare_active_osg_conf360_20261012_r1; SC=$PUB/active_redesign_20261012/score_active_ref_v1.py;;
  *)       PK=$PUB/bare_active_und_abl_conf360_20261019_r1; SC=$PK/score_active_ref_v1.py;;
esac
RUN=$PK/$arm/runs/$tag; OUT=$PK/ref_scores_trial_active/$arm/$tag
t0=$(date +%s)
env CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $HPY -B $SC --run $RUN --gpu 4 --out $OUT
rc=$?
echo "### score exit $rc seconds $(( $(date +%s)-t0 ))"
cat $OUT/complete.json 2>/dev/null; echo
[ $rc = 0 ] && CUDA_VISIBLE_DEVICES= $HPY -B $H/trial/active/compare.py $arm $tag $idx $OUT
echo "### compare exit $?"
