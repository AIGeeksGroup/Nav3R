#!/bin/bash
# Run inside the sandbox.  Re-run the comparator for every scored trial run (no re-scoring, no GPU).
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
PUB=$W/runtime/publication
HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
P=$PUB/bare_active_osg_conf360_20261012_r1
A=$PUB/bare_active_und_abl_conf360_20261019_r1
export CUDA_VISIBLE_DEVICES=
for spec in "E1 trial_active_a 96,351 $P" "e1p1 trial_active_a 96,351 $P" "e1p1 trial_active_b 351 $P" "abl_raw trial_active_a 96,351 $A" "abl_fshuf trial_active_a 96,351 $A"; do
  set -- $spec
  [ -f $4/ref_scores_trial_active/$1/$2/complete.json ] && $HPY -B $H/trial/active/compare.py $1 $2 $3 $4/ref_scores_trial_active/$1/$2
done
if [ -f $P/ref_scores_trial_active/e1p1/trial_active_c/complete.json ]; then
  $HPY -B $H/trial/active/compare.py e1p1 trial_active_c 96,351 $P/ref_scores_trial_active/e1p1/trial_active_c
fi
