#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
selection="$cpl/selections/v187_cpl_smoke2.json"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
out="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901"

for path in "$selection" "$resume" "$out/preregistration.json" \
  "$out/preregistration_amendment_r4_role_separated_recovery.json"; do
  test -s "$path"
done

date -Is > "$out/role_separated_recovery_launched_at.txt"
for condition in ptv3_zero semantic_zero semantic_shuffle; do
  bash "$resume" "$selection" "$out" "$condition" 5 6 0-1 \
    "rolesep_${condition}" 8
done
date -Is > "$out/role_separated_recovery_completed_at.txt"
