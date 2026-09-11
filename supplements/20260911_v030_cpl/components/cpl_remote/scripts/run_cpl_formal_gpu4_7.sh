#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
finalizer="$cpl/scripts/finalize_cpl_runs.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
fresh="$cpl/selections/v191_cpl_fresh917.json"
full="$cpl/selections/full_val36_all_valid.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
v191="$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901"

for path in "$resume" "$finalizer" "$panel" "$fresh" "$full" "$prereg" "$smoke"; do
  test -s "$path"
done
jq -e '.status == "passed"' "$smoke" >/dev/null
test ! -e "$v187"
test ! -e "$v189"
test ! -e "$v191"
mkdir -p "$v187/logs" "$v189/logs" "$v191/logs"
for target in "$v187" "$v189" "$v191"; do
  cp "$prereg" "$target/preregistration.json"
  cp "$cpl/protocol/preregistration_amendment_r1_runtime_source_path.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r2_no_point_abstention.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r3_infrastructure_resume.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r4_role_separated_recovery.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r5_same_device_zero_pair.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r6_same_state_zero_gate.json" "$target/"
  cp "$cpl/protocol/preregistration_amendment_r7_formal_role_separated_concurrency.json" "$target/"
  date -Is > "$target/launched_at.txt"
done
cp "$panel" "$v187/selection.json"
cp "$panel" "$v189/selection.json"
cp "$fresh" "$v191/selection_fresh917.json"
cp "$full" "$v191/selection_full983.json"
cp "$panel" "$v191/selection_prior66.json"
sha256sum "$panel" "$fresh" "$full" "$prereg" "$resume" "$finalizer" \
  "$cpl/scripts/run_cpl_formal_gpu4_7.sh" \
  "$cpl/code/nav3r/navigation/objectnav_online.py" \
  "$cpl/code/scripts/run_mtu3d_objectnav_ab.py" \
  "$cpl/code/scripts/mtu3d_objectnav_worker.py" \
  "$cpl/code/scripts/run_objectnav_v26_eval_h100.sh" \
  > "$v191/formal_input_sha256s.txt"
cp "$v191/formal_input_sha256s.txt" "$v187/"
cp "$v191/formal_input_sha256s.txt" "$v189/"

cpl_conditions=(baseline correct coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
cpl_shards=("0-16" "17-33" "34-49" "50-65")

run_cpl_job() {
  local job="$1" condition_index shard_index condition output worker render
  condition_index=$((job / 4))
  shard_index=$((job % 4))
  condition="${cpl_conditions[$condition_index]}"
  if [[ "$condition_index" -lt 3 ]]; then output="$v187"; else output="$v189"; fi
  # Keep every paired condition for a panel shard on one immutable physical
  # worker/render pair.  Dedicated roles avoid the native exit-134 contention
  # observed when one GPU alternated between model-worker and EGL renderer.
  if [[ "$shard_index" -lt 2 ]]; then
    worker=4; render=5
  else
    worker=6; render=7
  fi
  bash "$resume" "$panel" "$output" "$condition" "$worker" "$render" \
    "${cpl_shards[$shard_index]}" "panel_shard${shard_index}" 8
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
  if [[ "$slot" -lt 6 ]]; then
    worker=4; render=5
  else
    worker=6; render=7
  fi
  for job in "$slot" "$((slot + 12))" "$((slot + 24))" "$((slot + 36))"; do
    [[ "$job" -lt 40 ]] || continue
    run_cpl_job "$job"
  done
  indices="$(fresh_indices "$slot")"
  case $((slot % 3)) in
    0) order="baseline correct raw_rgbd" ;;
    1) order="correct raw_rgbd baseline" ;;
    2) order="raw_rgbd baseline correct" ;;
  esac
  for condition in $order; do
    bash "$resume" "$fresh" "$v191" "$condition" "$worker" "$render" \
      "$indices" "fresh_slot${slot}" 8
  done
}

pids=()
for slot in $(seq 0 11); do
  run_slot "$slot" &
  pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$v191/slot_pids.txt"
cp "$v191/slot_pids.txt" "$v187/"
cp "$v191/slot_pids.txt" "$v189/"

failed=0
printf 'slot\tpid\texit_code\n' > "$v191/slot_exit_status.tsv"
for slot in "${!pids[@]}"; do
  status=0
  wait "${pids[$slot]}" || status=$?
  printf '%s\t%s\t%s\n' "$slot" "${pids[$slot]}" "$status" >> "$v191/slot_exit_status.tsv"
  [[ "$status" -eq 0 ]] || failed=1
done
cp "$v191/slot_exit_status.tsv" "$v187/"
cp "$v191/slot_exit_status.tsv" "$v189/"
test "$failed" -eq 0

bash "$finalizer" > "$cpl/logs/formal_finalize.log" 2>&1
printf 'ObjectNav v187_cpl/v189_cpl/v191_cpl formal execution: COMPLETE\n'
