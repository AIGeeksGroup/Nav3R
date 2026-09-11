#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
finalizer="$cpl/scripts/finalize_cpl_mechanism66.sh"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
amendment="$cpl/protocol/preregistration_amendment_r13_mechanism66_resume.json"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901/smoke_audit_causal_same_state.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
status_file="$v189/queue_status_r7_mechanism66.tsv"
flag45="$v189/primary_ready_pair45_r7.flag"
flag67="$v189/primary_ready_pair67_r7.flag"
primary_complete="$v189/primary_controls_complete_r7.flag"

for path in "$resume" "$finalizer" "$panel" "$prereg" "$amendment" "$smoke"; do
  test -s "$path"
done
jq -e '.status == "passed"' "$smoke" >/dev/null
test ! -e "$flag45"
test ! -e "$flag67"
test ! -e "$primary_complete"
mkdir -p "$v187" "$v189"
cp "$amendment" "$v187/"
cp "$amendment" "$v189/"
date -Is > "$v189/mechanism66_r7_started_at.txt"
sha256sum "$panel" "$prereg" "$amendment" "$resume" "$finalizer" \
  "$cpl/scripts/run_cpl_mechanism66_gpu4_7_r7.sh" \
  "$cpl/scripts/analyze_cpl66.py" > "$v189/formal_input_sha256s_r7_mechanism66.txt"

shards=("0-16" "17-33" "34-49" "50-65")
workers=(4 5 6 7)
renders=(5 4 7 6)
primary=(coordinate ptv3_zero wrong_scene_1)
secondary=(wrong_scene_2 wrong_scene_3 raw_rgbd semantic_shuffle semantic_zero)

condition_output() {
  case "$1" in
    coordinate) printf '%s' "$v187" ;;
    *) printf '%s' "$v189" ;;
  esac
}

append_status() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" "$4" "$5" "$6" >> "$status_file"
}

run_one() {
  local queue="$1" condition="$2" slot="$3" output pid status
  output="$(condition_output "$condition")"
  bash "$resume" "$panel" "$output" "$condition" "${workers[$slot]}" \
    "${renders[$slot]}" "${shards[$slot]}" \
    "mechanism66_${condition}_slot${slot}_r7" 8 & pid="$!"
  status=0
  wait "$pid" || status=$?
  append_status "$queue" "$condition" "$slot" "$pid" "$status" "${shards[$slot]}"
  test "$status" -eq 0
}

run_pair() {
  local queue="$1" first="$2" second="$3" flag="$4" condition slot
  for condition in "${primary[@]}"; do
    for slot in "$first" "$second"; do
      run_one "$queue" "$condition" "$slot"
    done
  done
  date -Is > "$flag"
  for condition in "${secondary[@]}"; do
    for slot in "$first" "$second"; do
      run_one "$queue" "$condition" "$slot"
    done
  done
}

printf 'timestamp\tqueue\tcondition\tslot\tpid\texit_code\tindices\n' > "$status_file"
run_pair pair45 0 1 "$flag45" & pid45="$!"
run_pair pair67 2 3 "$flag67" & pid67="$!"

while kill -0 "$pid45" 2>/dev/null || kill -0 "$pid67" 2>/dev/null; do
  if [[ ! -e "$primary_complete" && -s "$flag45" && -s "$flag67" ]]; then
    date -Is > "$primary_complete"
  fi
  sleep 60
done

status45=0
status67=0
wait "$pid45" || status45=$?
wait "$pid67" || status67=$?
test "$status45" -eq 0 -a "$status67" -eq 0
test -s "$flag45" -a -s "$flag67"
if [[ ! -e "$primary_complete" ]]; then
  date -Is > "$primary_complete"
fi
bash "$finalizer" > "$cpl/logs/formal_finalize_mechanism66_r7.log" 2>&1
printf 'ObjectNav cpl all-scene mechanism66 r7: COMPLETE\n'

