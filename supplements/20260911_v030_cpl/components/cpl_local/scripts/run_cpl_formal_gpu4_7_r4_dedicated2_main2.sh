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
scope_amendment="$cpl/protocol/preregistration_amendment_r8_main983_two_arm.json"
cross4_amendment="$cpl/protocol/preregistration_amendment_r9_safe_cross4_execution.json"
infra_amendment="$cpl/protocol/preregistration_amendment_r10_alternating_dedicated2_execution.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
v191="$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901"

for path in "$resume" "$finalizer" "$panel" "$fresh" "$full" "$prereg" \
  "$scope_amendment" "$cross4_amendment" "$infra_amendment" "$smoke"; do
  test -s "$path"
done
jq -e '.status == "passed"' "$smoke" >/dev/null
test "$(find "$v191" -type f -name 'records_*.jsonl' | wc -l)" -eq 0

for target in "$v187" "$v189" "$v191"; do
  cp "$infra_amendment" "$target/"
  date -Is > "$target/resumed_alternating_dedicated2_at.txt"
done

sha256sum "$panel" "$fresh" "$full" "$prereg" "$scope_amendment" \
  "$cross4_amendment" "$infra_amendment" "$resume" "$finalizer" \
  "$cpl/scripts/run_cpl_formal_gpu4_7_r4_dedicated2_main2.sh" \
  "$cpl/scripts/analyze_cpl983.py" \
  > "$v191/formal_input_sha256s_r4_dedicated2_main2.txt"
cp "$v191/formal_input_sha256s_r4_dedicated2_main2.txt" "$v187/"
cp "$v191/formal_input_sha256s_r4_dedicated2_main2.txt" "$v189/"

conditions=(baseline correct coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
shards=("0-16" "17-33" "34-49" "50-65")
workers=(4 5 6 7)
renders=(5 4 7 6)

condition_output() {
  case "$1" in
    baseline|correct|coordinate) printf '%s' "$v187" ;;
    *) printf '%s' "$v189" ;;
  esac
}

run_panel_pair() {
  local condition="$1" first="$2" second="$3" output p1 p2 status1 status2
  output="$(condition_output "$condition")"
  bash "$resume" "$panel" "$output" "$condition" "${workers[$first]}" \
    "${renders[$first]}" "${shards[$first]}" \
    "panel_shard${first}_r4_dedicated2" 8 & p1="$!"
  bash "$resume" "$panel" "$output" "$condition" "${workers[$second]}" \
    "${renders[$second]}" "${shards[$second]}" \
    "panel_shard${second}_r4_dedicated2" 8 & p2="$!"
  status1=0; status2=0
  wait "$p1" || status1=$?
  wait "$p2" || status2=$?
  printf '%s\tpanel\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$condition" \
    "$first" "$p1" "$status1" "${shards[$first]}" >> "$v191/phase_status_r4_dedicated2.tsv"
  printf '%s\tpanel\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$condition" \
    "$second" "$p2" "$status2" "${shards[$second]}" >> "$v191/phase_status_r4_dedicated2.tsv"
  test "$status1" -eq 0 -a "$status2" -eq 0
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
  local slot="$1" indices order condition
  indices="$(fresh_indices "$slot")"
  if ((slot % 2 == 0)); then order="baseline correct"; else order="correct baseline"; fi
  for condition in $order; do
    bash "$resume" "$fresh" "$v191" "$condition" "${workers[$slot]}" \
      "${renders[$slot]}" "$indices" "fresh_slot${slot}_r4_dedicated2" 8
  done
}

run_fresh_pair() {
  local first="$1" second="$2" p1 p2 status1 status2
  run_fresh_slot "$first" & p1="$!"
  run_fresh_slot "$second" & p2="$!"
  status1=0; status2=0
  wait "$p1" || status1=$?
  wait "$p2" || status2=$?
  printf '%s\tfresh\tall\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$first" \
    "$p1" "$status1" "$(fresh_indices "$first")" >> "$v191/phase_status_r4_dedicated2.tsv"
  printf '%s\tfresh\tall\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$second" \
    "$p2" "$status2" "$(fresh_indices "$second")" >> "$v191/phase_status_r4_dedicated2.tsv"
  test "$status1" -eq 0 -a "$status2" -eq 0
}

printf 'timestamp\tscope\tcondition\tshard\tpid\texit_code\tindices\n' \
  > "$v191/phase_status_r4_dedicated2.tsv"
for condition in "${conditions[@]}"; do
  run_panel_pair "$condition" 0 2
  run_panel_pair "$condition" 1 3
done
run_fresh_pair 0 2
run_fresh_pair 1 3

cp "$v191/phase_status_r4_dedicated2.tsv" "$v187/"
cp "$v191/phase_status_r4_dedicated2.tsv" "$v189/"
bash "$finalizer" > "$cpl/logs/formal_finalize_main2.log" 2>&1
printf 'ObjectNav cpl alternating-dedicated2 controls + full983 baseline/correct: COMPLETE\n'
