#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
primary_finalizer="$cpl/scripts/finalize_cpl_primary66.sh"
full_finalizer="$cpl/scripts/finalize_cpl_mechanism66.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
amendment="$cpl/protocol/preregistration_amendment_r16_single_context_formal_resume.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
status_file="$v189/queue_status_r11_single_context.tsv"

for path in "$resume" "$primary_finalizer" "$full_finalizer" "$panel" "$amendment"; do test -s "$path"; done
cp "$amendment" "$v187/"
cp "$amendment" "$v189/"
date -Is > "$v189/mechanism66_r11_started_at.txt"
sha256sum "$panel" "$amendment" "$resume" "$primary_finalizer" "$full_finalizer" \
  "$cpl/scripts/analyze_cpl_primary66.py" "$cpl/scripts/run_cpl_mechanism66_single_r11.sh" \
  > "$v189/formal_input_sha256s_r11_single_context.txt"

primary=(coordinate ptv3_zero wrong_scene_1)
secondary=(wrong_scene_2 wrong_scene_3 raw_rgbd semantic_shuffle semantic_zero)
shards=("0-16" "17-33" "34-49" "50-65")
condition_output() { case "$1" in coordinate) printf '%s' "$v187" ;; *) printf '%s' "$v189" ;; esac; }
run_one() {
  local condition="$1" slot="$2" output status
  output="$(condition_output "$condition")"
  status=0
  bash "$resume" "$panel" "$output" "$condition" 5 6 "${shards[$slot]}" \
    "mechanism66_${condition}_slot${slot}_r11_single" 12 || status=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$condition" "$slot" "$status" "${shards[$slot]}" >> "$status_file"
  test "$status" -eq 0
}

printf 'timestamp\tcondition\tslot\texit_code\tindices\n' > "$status_file"
for condition in "${primary[@]}"; do for slot in 0 1 2 3; do run_one "$condition" "$slot"; done; done
bash "$primary_finalizer" > "$cpl/logs/formal_finalize_primary66_r11.log" 2>&1
date -Is > "$v189/primary_controls_complete_r11.flag"
for condition in "${secondary[@]}"; do for slot in 0 1 2 3; do run_one "$condition" "$slot"; done; done
bash "$full_finalizer" > "$cpl/logs/formal_finalize_mechanism66_r11.log" 2>&1
date -Is > "$v189/mechanism66_r11_completed_at.txt"
printf 'ObjectNav cpl mechanism66 single-context formal resume: COMPLETE\n'

