#!/bin/bash
# Run inside the sandbox.  Does the frozen scorer work on a FROZEN run dir now that its observed frames are deleted?  (expected: no)
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
PUB=$W/runtime/publication
HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
P=$PUB/bare_active_osg_conf360_20261012_r1
RUN=$P/e1p1/runs/chunk_096
echo "frames dir entries: $(ls $RUN/understanding/observed_frames | wc -l); npz files: $(find $RUN/understanding/observed_frames -name '*.npz' | wc -l)"
echo "manifests: $(ls $RUN/understanding/observed_frames_manifest | wc -l); selected_points: $(ls $RUN/understanding/selected_points | wc -l)"
env CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $HPY -B $PUB/active_redesign_20261012/score_active_ref_v1.py --run $RUN --gpu 4 --out $P/ref_scores_trial_active/frozen_rescore_test/chunk_096 2>&1 | grep -v "SSD Load" | tail -6
echo "### scorer exit ${PIPESTATUS[0]}"
