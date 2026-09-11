#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
finalizer="$cpl/scripts/finalize_cpl_runs_main2.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
fresh="$cpl/selections/v191_cpl_fresh917.json"
full="$cpl/selections/full_val36_all_valid.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
amendment="$cpl/protocol/preregistration_amendment_r8_main983_two_arm.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
v191="$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901"

for path in "$resume" "$finalizer" "$panel" "$fresh" "$full" "$prereg" "$amendment" "$smoke"; do
  test -s "$path"
done
jq -e '.status == "passed"' "$smoke" >/dev/null
for target in "$v187" "$v189" "$v191"; do
  test -d "$target"
  cp "$amendment" "$target/"
  date -Is > "$target/resumed_main983_two_arm_at.txt"
done
test "$(find "$v191" -type f -name 'records_*.jsonl' | wc -l)" -eq 0

sha256sum "$panel" "$fresh" "$full" "$prereg" "$amendment" "$resume" \
  "$finalizer" "$cpl/scripts/run_cpl_formal_gpu4_7_r2_main2.sh" \
  "$cpl/scripts/analyze_cpl983.py" \
  > "$v191/formal_input_sha256s_r2_main2.txt"
cp "$v191/formal_input_sha256s_r2_main2.txt" "$v187/"
cp "$v191/formal_input_sha256s_r2_main2.txt" "$v189/"

cpl_conditions=(baseline correct coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
cpl_shards=("0-16" "17-33" "34-49" "50-65")

run_cpl_job() {
  local job="$1" condition_index shard_index condition output worker render
  condition_index=$((job / 4))
  shard_index=$((job % 4))
  condition="${cpl_conditions[$condition_index]}"
  if [[ "$condition_index" -lt 3 ]]; then output="$v187"; else output="$v189"; fi
  if [[ "$shard_index" -lt 2 ]]; then worker=4; render=5; else worker=6; render=7; fi
  bash "$resume" "$panel" "$output" "$condition" "$worker" "$render" \
    "${cpl_shards[$shard_index]}" "panel_shard${shard_index}_r2_main2" 8
}

fresh_indices() {
  local slot="$1" start count end
  start=$((slot * 76 + (slot < 5 ? slot : 5)))
  if [[ "$slot" -lt 5 ]]; then count=77; else count=76; fi
  end=$((start + count - 1))
  printf '%s-%s' "$start" "$end"
}

run_slot() {
  local slot="$1" job worker render indices order condition
  if [[ "$slot" -lt 6 ]]; then worker=4; render=5; else worker=6; render=7; fi
  for job in "$slot" "$((slot + 12))" "$((slot + 24))" "$((slot + 36))"; do
    [[ "$job" -lt 40 ]] || continue
    run_cpl_job "$job"
  done
  indices="$(fresh_indices "$slot")"
  if ((slot % 2 == 0)); then order="baseline correct"; else order="correct baseline"; fi
  for condition in $order; do
    bash "$resume" "$fresh" "$v191" "$condition" "$worker" "$render" \
      "$indices" "fresh_slot${slot}_r2_main2" 8
  done
}

pids=()
for slot in $(seq 0 11); do
  run_slot "$slot" &
  pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$v191/slot_pids_r2_main2.txt"
cp "$v191/slot_pids_r2_main2.txt" "$v187/"
cp "$v191/slot_pids_r2_main2.txt" "$v189/"

failed=0
printf 'slot\tpid\texit_code\n' > "$v191/slot_exit_status_r2_main2.tsv"
for slot in "${!pids[@]}"; do
  status=0
  wait "${pids[$slot]}" || status=$?
  printf '%s\t%s\t%s\n' "$slot" "${pids[$slot]}" "$status" >> "$v191/slot_exit_status_r2_main2.tsv"
  [[ "$status" -eq 0 ]] || failed=1
done
cp "$v191/slot_exit_status_r2_main2.tsv" "$v187/"
cp "$v191/slot_exit_status_r2_main2.tsv" "$v189/"
test "$failed" -eq 0

bash "$finalizer" > "$cpl/logs/formal_finalize_main2.log" 2>&1
printf 'ObjectNav cpl balanced66 controls + full983 baseline/correct: COMPLETE\n'
