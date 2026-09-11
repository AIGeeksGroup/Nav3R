#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
cpl="$root/runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
selection="$cpl/selections/v187_cpl_val36_balanced66.json"
output="$root/runtime/objectnav_hm3d_v2/cpl_infra_concurrency4_r4_20260901"

pids=()
bash "$resume" "$selection" "$output" baseline 4 5 0 infra4_slot0 1 & pids+=("$!")
bash "$resume" "$selection" "$output" baseline 4 5 1 infra4_slot1 1 & pids+=("$!")
bash "$resume" "$selection" "$output" baseline 6 7 2 infra4_slot2 1 & pids+=("$!")
bash "$resume" "$selection" "$output" baseline 6 7 3 infra4_slot3 1 & pids+=("$!")

failed=0
mkdir -p "$output"
printf 'slot\tpid\texit_code\n' > "$output/slot_exit_status.tsv"
for slot in "${!pids[@]}"; do
  status=0
  wait "${pids[$slot]}" || status=$?
  printf '%s\t%s\t%s\n' "$slot" "${pids[$slot]}" "$status" \
    >> "$output/slot_exit_status.tsv"
  [[ "$status" -eq 0 ]] || failed=1
done
test "$failed" -eq 0
printf 'concurrency4 infrastructure diagnostic: COMPLETE\n'
