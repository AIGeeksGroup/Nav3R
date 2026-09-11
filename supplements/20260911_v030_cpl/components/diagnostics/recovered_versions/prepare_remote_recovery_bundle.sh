#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
recovery="$root/runtime/publication/recovery_v182_v191_20260831"

mkdir -p \
  "$recovery/audits" \
  "$recovery/code/v187_formal" \
  "$recovery/code/v189" \
  "$recovery/code/v191" \
  "$recovery/historical_sources/v187" \
  "$recovery/historical_sources/v189" \
  "$recovery/large_assets" \
  "$recovery/original_runs"

if [[ ! -e "$recovery/code/v187_formal/code/.copied_from_v183_staging" ]]; then
  cp -a "$root/runtime/staging/v183_active_class_safe_20260823/code/." \
    "$recovery/code/v187_formal/code/"
  touch "$recovery/code/v187_formal/code/.copied_from_v183_staging"
fi

if [[ ! -e "$recovery/code/v189/.copied_from_v189_staging" ]]; then
  cp -a "$root/runtime/staging/v189_v187_full_ablation66_20260824/." \
    "$recovery/code/v189/"
  touch "$recovery/code/v189/.copied_from_v189_staging"
fi

if [[ ! -e "$recovery/code/v191/.copied_from_v191_staging" ]]; then
  cp -a "$root/runtime/staging/v191_v187_full386_20260824/." \
    "$recovery/code/v191/"
  touch "$recovery/code/v191/.copied_from_v191_staging"
fi

ln -sfn \
  "$root/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822" \
  "$recovery/large_assets/v182_training_cache"
ln -sfn \
  "$root/runtime/publication/hf_objectnav_v182_v191_20260824/experiments/objectnav_v182_v187_v189_v191" \
  "$recovery/large_assets/hf_publication_payload"
ln -sfn \
  "$root/runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823" \
  "$recovery/original_runs/v187_main66"
ln -sfn \
  "$root/runtime/objectnav_hm3d_v2/v187_state_synced_coordinate66_r1_20260823" \
  "$recovery/original_runs/v187_coordinate66"
ln -sfn \
  "$root/runtime/objectnav_hm3d_v2/v189_v187_full_ablation66_r1_20260824" \
  "$recovery/original_runs/v189_ablation66"
ln -sfn \
  "$root/runtime/objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824" \
  "$recovery/original_runs/v191_fresh320_full386"

historical_pyc="$root/runtime/staging/v183_active_class_safe_20260823/code/scripts/__pycache__/run_mtu3d_objectnav_ab.cpython-39.pyc"
if [[ -f "$historical_pyc" ]]; then
  cp -p "$historical_pyc" "$recovery/historical_sources/v187/"
fi

printf '%s\n' \
  'This directory is a non-duplicating recovery index for authentic V182/V187/V189/V191 assets.' \
  'Large directories are symlinks to the original experiment outputs; code snapshots are independent copies.' \
  'The exact formal V187 runner and formal V189 analyzer are uploaded after this preparation step.' \
  > "$recovery/README.txt"

echo "prepared=$recovery"
find "$recovery" -maxdepth 2 -mindepth 1 -printf '%y %p -> %l\n' | sort
