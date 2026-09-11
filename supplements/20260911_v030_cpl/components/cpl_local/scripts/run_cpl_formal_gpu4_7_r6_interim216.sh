#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
finalizer="$cpl/scripts/finalize_cpl_interim216.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
interim_selection="$cpl/selections/v191_cpl_interim216_val36.json"
remainder_selection="$cpl/selections/v191_cpl_remainder701.json"
amendment="$cpl/protocol/preregistration_amendment_r12_interim216_all36.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
interim="$runtime/objectnav_hm3d_v2/v191_cpl_interim216_val36_r1_20260902"
status_file="$interim/queue_status_r6_interim216.tsv"

for path in "$resume" "$finalizer" "$panel" "$interim_selection" \
  "$remainder_selection" "$amendment" "$smoke"; do test -s "$path"; done
jq -e '.status == "passed"' "$smoke" >/dev/null
mkdir -p "$interim"
cp "$amendment" "$interim/"
date -Is > "$interim/started_at.txt"
sha256sum "$panel" "$interim_selection" "$remainder_selection" "$amendment" \
  "$resume" "$finalizer" "$cpl/scripts/analyze_cpl282_interim.py" \
  "$cpl/scripts/run_cpl_formal_gpu4_7_r6_interim216.sh" \
  > "$interim/formal_input_sha256s_r6_interim216.txt"

panel_shards=("0-16" "17-33" "34-49" "50-65")
interim_shards=("0-53" "54-107" "108-161" "162-215")
workers=(4 5 6 7)
renders=(5 4 7 6)

append_status() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" "$4" "$5" "$6" "$7" >> "$status_file"
}

run_one() {
  local queue="$1" scope="$2" selection="$3" output="$4" condition="$5" slot="$6" indices="$7" pid status
  bash "$resume" "$selection" "$output" "$condition" "${workers[$slot]}" \
    "${renders[$slot]}" "$indices" "${scope}_slot${slot}_r6_interim216" 8 & pid="$!"
  status=0; wait "$pid" || status=$?
  append_status "$queue" "$scope" "$condition" "$slot" "$pid" "$status" "$indices"
  test "$status" -eq 0
}

run_pair() {
  local queue="$1" first="$2" second="$3" condition slot order
  for condition in baseline correct; do
    for slot in "$first" "$second"; do
      run_one "$queue" panel "$panel" "$v187" "$condition" "$slot" "${panel_shards[$slot]}"
    done
  done
  for slot in "$first" "$second"; do
    if ((slot % 2 == 0)); then order="baseline correct"; else order="correct baseline"; fi
    for condition in $order; do
      run_one "$queue" interim216 "$interim_selection" "$interim" "$condition" "$slot" "${interim_shards[$slot]}"
    done
  done
}

printf 'timestamp\tqueue\tscope\tcondition\tslot\tpid\texit_code\tindices\n' > "$status_file"
run_pair pair45 0 1 & pid45="$!"
run_pair pair67 2 3 & pid67="$!"
status45=0; status67=0
wait "$pid45" || status45=$?
wait "$pid67" || status67=$?
test "$status45" -eq 0 -a "$status67" -eq 0
bash "$finalizer" > "$cpl/logs/formal_finalize_interim216.log" 2>&1
printf 'ObjectNav cpl r6 interim216 all-scene paired evaluation: COMPLETE\n'
