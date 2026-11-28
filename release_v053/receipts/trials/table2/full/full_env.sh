# Paths for the full Table II run. Inside the sandbox: code, overlay and records from the restored tree; only data.tar.gz and public-model links come from _orig.
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
TT=$H/trial/table2
T=$TT/full
TF=$H/_orig/runtime/publication/release_prep_20261105_r1/table2_full
PUB=$W/runtime/publication
P=$PUB/physbench_binary5_reproduction_20260912
S=$PUB/nav3r_v030_supplement_20260911
E=$PUB/icra2027_v011_new_experiments_20260831
HC=$W/runtime/staging/icra_v011_e4_formal_20260831/hm3d_phase3am_frozen
XC=$W/runtime/staging/icra_v011_e4_formal_20260831/external_phase3aq
PY=$W/runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python
OVERLAY=$S/reconstruction_dependency_overlay_r2_20260912
WEIGHTS=$W/runtime/zplusm/checkpoints/model.safetensors
MVS=$W/runtime/mvsplat/checkpoints/re10k.ckpt
BW=$T/binary5_rebuilt.safetensors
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
