#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
early_finalizer="$cpl/scripts/finalize_cpl_main983_early.sh"
finalizer="$cpl/scripts/finalize_cpl_runs_main2.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
fresh="$cpl/selections/v191_cpl_fresh917.json"
full="$cpl/selections/full_val36_all_valid.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
scope_amendment="$cpl/protocol/preregistration_amendment_r8_main983_two_arm.json"
cross4_amendment="$cpl/protocol/preregistration_amendment_r9_safe_cross4_execution.json"
dedicated2_amendment="$cpl/protocol/preregistration_amendment_r10_alternating_dedicated2_execution.json"
queue_amendment="$cpl/protocol/preregistration_amendment_r11_independent_pairs_main_first.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
v191="$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901"
status_file="$v191/queue_status_r5_independentq.tsv"
flag45="$v191/main_ready_pair45_r5.flag"
flag67="$v191/main_ready_pair67_r5.flag"

for path in "$resume" "$early_finalizer" "$finalizer" "$panel" "$fresh" \
  "$full" "$prereg" "$scope_amendment" "$cross4_amendment" \
  "$dedicated2_amendment" "$queue_amendment" "$smoke"; do
  test -s "$path"
done
jq -e '.status == "passed"' "$smoke" >/dev/null

for target in "$v187" "$v189" "$v191"; do
  cp "$queue_amendment" "$target/"
  date -Is > "$target/resumed_independent_pairs_main_first_at.txt"
done
rm -f "$flag45" "$flag67"

sha256sum "$panel" "$fresh" "$full" "$prereg" "$scope_amendment" \
  "$cross4_amendment" "$dedicated2_amendment" "$queue_amendment" \
  "$resume" "$early_finalizer" "$finalizer" \
  "$cpl/scripts/run_cpl_formal_gpu4_7_r5_independent_pairs_main_first.sh" \
  "$cpl/scripts/analyze_cpl983.py" \
  > "$v191/formal_input_sha256s_r5_independentq_main_first.txt"
cp "$v191/formal_input_sha256s_r5_independentq_main_first.txt" "$v187/"
cp "$v191/formal_input_sha256s_r5_independentq_main_first.txt" "$v189/"

shards=("0-16" "17-33" "34-49" "50-65")
workers=(4 5 6 7)
renders=(5 4 7 6)
control_conditions=(coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)

condition_output() {
  case "$1" in
    baseline|correct|coordinate) printf '%s' "$v187" ;;
    *) printf '%s' "$v189" ;;
  esac
}

append_status() {
  local queue="$1" scope="$2" condition="$3" slot="$4" pid="$5" exit_code="$6" indices="$7"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$queue" \
    "$scope" "$condition" "$slot" "$pid" "$exit_code" "$indices" >> "$status_file"
}

run_panel_slot() {
  local queue="$1" condition="$2" slot="$3" output pid status
  output="$(condition_output "$condition")"
  bash "$resume" "$panel" "$output" "$condition" "${workers[$slot]}" \
    "${renders[$slot]}" "${shards[$slot]}" \
    "panel_shard${slot}_r5_independentq" 8 & pid="$!"
  status=0
  wait "$pid" || status=$?
  append_status "$queue" panel "$condition" "$slot" "$pid" "$status" "${shards[$slot]}"
  test "$status" -eq 0
}

fresh_indices() {
  local slot="$1" start count end
  if [[ "$slot" -eq 0 ]]; then start=0; count=230
  else start=$((230 + (slot - 1) * 229)); count=229
  fi
  end=$((start + count - 1))
  printf '%s-%s' "$start" "$end"
}

run_fresh_slot() {
  local queue="$1" slot="$2" indices order condition pid status
  indices="$(fresh_indices "$slot")"
  if ((slot % 2 == 0)); then order="baseline correct"; else order="correct baseline"; fi
  for condition in $order; do
    bash "$resume" "$fresh" "$v191" "$condition" "${workers[$slot]}" \
      "${renders[$slot]}" "$indices" "fresh_slot${slot}_r5_independentq" 8 & pid="$!"
    status=0
    wait "$pid" || status=$?
    append_status "$queue" fresh "$condition" "$slot" "$pid" "$status" "$indices"
    test "$status" -eq 0
  done
}

run_pair_queue() {
  local queue="$1" first="$2" second="$3" flag="$4" condition slot
  for condition in baseline correct; do
    for slot in "$first" "$second"; do
      run_panel_slot "$queue" "$condition" "$slot"
    done
  done
  for slot in "$first" "$second"; do
    run_fresh_slot "$queue" "$slot"
  done
  date -Is > "$flag"
  for condition in "${control_conditions[@]}"; do
    for slot in "$first" "$second"; do
      run_panel_slot "$queue" "$condition" "$slot"
    done
  done
}

printf 'timestamp\tqueue\tscope\tcondition\tslot\tpid\texit_code\tindices\n' > "$status_file"
run_pair_queue pair45 0 1 "$flag45" & queue45_pid="$!"
run_pair_queue pair67 2 3 "$flag67" & queue67_pid="$!"

early_done=false
while kill -0 "$queue45_pid" 2>/dev/null || kill -0 "$queue67_pid" 2>/dev/null; do
  if [[ "$early_done" == false && -s "$flag45" && -s "$flag67" ]]; then
    bash "$early_finalizer" > "$cpl/logs/formal_finalize_main983_early.log" 2>&1
    early_done=true
  fi
  sleep 60
done

status45=0; status67=0
wait "$queue45_pid" || status45=$?
wait "$queue67_pid" || status67=$?
test "$status45" -eq 0 -a "$status67" -eq 0
if [[ "$early_done" == false ]]; then
  test -s "$flag45" -a -s "$flag67"
  bash "$early_finalizer" > "$cpl/logs/formal_finalize_main983_early.log" 2>&1
fi

cp "$status_file" "$v187/"
cp "$status_file" "$v189/"
bash "$finalizer" > "$cpl/logs/formal_finalize_main2_r5.log" 2>&1
printf 'ObjectNav cpl independent dedicated pairs, main-first full run: COMPLETE\n'
