# Sourced inside the sandbox (sbx.sh).  Paths are the ORIGINAL paths; $W is the restored tree there; $O is the read-only original.
set -u
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
RT=$W/runtime
PUB=$RT/publication
S=$PUB/bare_redo_p1_20261007_r1
T=$H/trial/train
O=$H/_orig
PY=$RT/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
GT=$PUB/bare_redo_gt_train_20261007_r1/gt_clouds/train
LAB=$PUB/bare_redo_gt_train_20261007_r1/out
R2HEAD=$PUB/bare_r2_pointwise_semantics_20260920_r1/runs/pointsem_v2_prelim/best_pointsem.pt
OLDS1=$PUB/bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2
OUTCOMES=$PUB/bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json
HEAD=$PUB/bare_redo_head_20261007_r1/runs_strict/s_q_mlp_s777/best_head.pt
THETA_D_SRC=$PUB/bare_redo_head_20261007_r1/dec_override/dec_override_calibration_v2.json
FS1=$S/runs/s1_ft_v2
FR=$S/runs/rows_m5t09_v2_1
FV=$S/runs/verifier_v2_1_purity30
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
SAMPLE=$(cat $T/sample_idents.txt)
mkdir -p $T/prep $T/runs $T/logs
run() {  # run NAME CMD...   records exit code and seconds in stage_log.tsv
  local name=$1; shift
  local t0; t0=$(date +%s)
  echo "=== [$name] start $(date -u +%FT%TZ)"
  echo "=== [$name] cmd: $*"
  "$@"; local rc=$?
  local t1; t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$((t1-t0))" "$*" >> $T/stage_log.tsv
  echo "=== [$name] rc=$rc sec=$((t1-t0))"
  return $rc
}
