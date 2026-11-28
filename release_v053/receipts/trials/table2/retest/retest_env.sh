# Retest paths. The overlay and the test tar come from the restored tree only. Nothing here points at _orig.
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
T=$H/trial/table2/retest
PUB=$W/runtime/publication
P=$PUB/physbench_binary5_reproduction_20260912
S=$PUB/nav3r_v030_supplement_20260911
E=$PUB/icra2027_v011_new_experiments_20260831
A=$S/independent_audit_20260912/supplements/20260911_v030_cpl/components/reconstruction_frozen_release
HC=$W/runtime/staging/icra_v011_e4_formal_20260831/hm3d_phase3am_frozen
PY=$W/runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python
OVERLAY=$S/reconstruction_dependency_overlay_r2_20260912
TAR=$S/completion_r2_20260912/reconstruction_test_inputs.tar.gz
WEIGHTS=$W/runtime/zplusm/checkpoints/model.safetensors
MVS=$W/runtime/mvsplat/checkpoints/re10k.ckpt
DATA=$T/inputs/reconstruction/processed_hm3d
SCENE1=$E/configs/e4_smoke_hm3d_scene.txt
GPU=${GPU:-5}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1

ledger() {  # name command... ; records exit code and seconds
  n=$1; shift
  s=$(date +%s.%N)
  "$@"
  rc=$?
  e=$(date +%s.%N)
  printf '%s\t%s\t%.1f\n' "$n" "$rc" "$(echo "$e - $s" | bc)" >> "$T/run_ledger.tsv"
  echo "[ledger] $n exit=$rc"
  return $rc
}
