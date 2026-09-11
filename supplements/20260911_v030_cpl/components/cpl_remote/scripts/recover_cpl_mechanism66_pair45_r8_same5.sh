#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
missing_tool="$cpl/scripts/cpl_missing_indices.py"
finalizer="$cpl/scripts/finalize_cpl_mechanism66.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
amendment="$cpl/protocol/preregistration_amendment_r14_coordinate_slot1_infra_recovery.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
status_file="$v189/queue_status_r8_pair45_recovery.tsv"
pair45_flag="$v189/primary_ready_pair45_r7.flag"
primary_complete="$v189/primary_controls_complete_r7.flag"

for path in "$resume" "$missing_tool" "$finalizer" "$panel" "$amendment"; do test -s "$path"; done
mkdir -p "$v187" "$v189"
cp "$amendment" "$v187/"
cp "$amendment" "$v189/"
date -Is > "$v189/pair45_recovery_r8_started_at.txt"
sha256sum "$panel" "$amendment" "$resume" "$finalizer" \
  "$cpl/scripts/recover_cpl_mechanism66_pair45_r8_same5.sh" \
  > "$v189/formal_input_sha256s_r8_pair45_recovery.txt"

primary=(coordinate ptv3_zero wrong_scene_1)
secondary=(wrong_scene_2 wrong_scene_3 raw_rgbd semantic_shuffle semantic_zero)
shards=("0-16" "17-33")

condition_output() {
  case "$1" in coordinate) printf '%s' "$v187" ;; *) printf '%s' "$v189" ;; esac
}

run_one() {
  local condition="$1" slot="$2" output status
  output="$(condition_output "$condition")"
  status=0
  bash "$resume" "$panel" "$output" "$condition" 5 5 "${shards[$slot]}" \
    "mechanism66_${condition}_slot${slot}_r8_same5" 12 || status=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$condition" "$slot" "$status" "${shards[$slot]}" >> "$status_file"
  test "$status" -eq 0
}

printf 'timestamp\tcondition\tslot\texit_code\tindices\n' > "$status_file"
for condition in "${primary[@]}"; do
  for slot in 0 1; do run_one "$condition" "$slot"; done
done
date -Is > "$pair45_flag"
for condition in "${secondary[@]}"; do
  for slot in 0 1; do run_one "$condition" "$slot"; done
done

# The original pair67 queue owns indices 34-65.  Wait for exact identity
# completion only; no navigation metric is read or used here.
conditions=(coordinate ptv3_zero wrong_scene_1 wrong_scene_2 wrong_scene_3 raw_rgbd semantic_shuffle semantic_zero)
while true; do
  all_complete=true
  for condition in "${conditions[@]}"; do
    output="$(condition_output "$condition")"
    missing="$($python "$missing_tool" --selection "$panel" --condition-root "$output/$condition" --indices 0-65)"
    if [[ -n "$missing" ]]; then all_complete=false; fi
  done
  [[ "$all_complete" == true ]] && break
  sleep 60
done
date -Is > "$primary_complete"
bash "$finalizer" > "$cpl/logs/formal_finalize_mechanism66_r8_recovery.log" 2>&1
date -Is > "$v189/mechanism66_r8_recovery_completed_at.txt"
printf 'ObjectNav cpl mechanism66 pair45 recovery and finalization: COMPLETE\n'

