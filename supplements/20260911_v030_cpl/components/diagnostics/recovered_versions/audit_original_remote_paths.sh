#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814

echo '[staging v183]'
find "$root/runtime/staging/v183_active_class_safe_20260823" -maxdepth 2 -type d -printf '%p\n' | head -40

echo '[v189 launcher dirs]'
find "$root/runtime" -maxdepth 4 -type d -name '*v189*ablation*' -printf '%p\n' | head -30

echo '[large original dirs]'
for path in \
  "$root/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822" \
  "$root/runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823" \
  "$root/runtime/objectnav_hm3d_v2/v187_state_synced_coordinate66_r1_20260823" \
  "$root/runtime/objectnav_hm3d_v2/v189_v187_full_ablation66_r1_20260824" \
  "$root/runtime/objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824"
do
  if [[ -e "$path" ]]; then
    du -sh "$path"
  else
    echo "MISSING $path"
  fi
done
