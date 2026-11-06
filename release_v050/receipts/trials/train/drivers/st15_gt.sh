source $HOME/trial/train/drivers/common.sh
X=$PUB/bare_redo_gt_train_20261007_r1
PYH=$RT/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd $X || exit 9
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
# the shard commands of run_gt_full_v2.sh with --nshards 145 (one scene per shard: shard 105 = hWDDQnSDMXb, 3 episodes).
# The scripts refuse to write outside their package, so the trial folder is bound over the package's existing smoke/ dir in a private nested bwrap (restored tree unchanged).
G=$T/runs/gt_sample; rm -rf $G; mkdir -p $G
NB="bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $G $X/smoke --chdir $X"
run gt_export_scene105 $NB $PYH gt_cloud_export_v2.py --out $X/smoke/gt_clouds --tag 00 --shard 105 --nshards 145
run gt_labels_scene105 $NB $PYH train_semantic_labels_v2.py --out $X/smoke/out_shard --tag 00 --shard 105 --nshards 145
$PY $T/drivers/cmp_gt.py $G $X
