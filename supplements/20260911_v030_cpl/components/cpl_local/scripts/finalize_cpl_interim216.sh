#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
interim_selection="$cpl/selections/v191_cpl_interim216_val36.json"
amendment="$cpl/protocol/preregistration_amendment_r12_interim216_all36.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
interim="$runtime/objectnav_hm3d_v2/v191_cpl_interim216_val36_r1_20260902"
adapter_sha=39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b

audit_condition() {
  local run_root="$1" condition="$2" selection="$3" indices="$4" expected_files="$5"
  local mode policy
  policy=nav3r_zplusm_mtu3d; mode=none
  [[ "$condition" == baseline ]] && policy=mtu3d_baseline
  mapfile -t records < <(find "$run_root/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -ge "$expected_files"
  args=(--selection "$selection" --indices "$indices"
    --expected-control-mode "$mode"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --minimum-zplusm-acceptance 0.0 --expected-policy "$policy"
    --output "$run_root/${condition}_chain_audit.json")
  if [[ "$condition" != baseline ]]; then
    args+=(--expected-adapter-kind candidate_local_v182
      --expected-adapter-sha256 "$adapter_sha"
      --allow-cpl-no-point-baseline-abstention --require-zplusm)
  fi
  videos=()
  for record in "${records[@]}"; do args+=(--record "$record"); videos+=(--record "$record"); done
  "$python" "$cpl/code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$cpl/code/scripts/audit_navigation_videos_v30.py" \
    "${videos[@]}" --output "$run_root/${condition}_video_audit.json"
}

for condition in baseline correct; do
  audit_condition "$v187" "$condition" "$panel" 0-65 4
  audit_condition "$interim" "$condition" "$interim_selection" 0-215 4
done

"$python" "$cpl/code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$interim/correct" --output "$interim/correct_zplusm_summary.json" \
  > "$interim/correct_zplusm_summary.stdout.json"
"$python" "$cpl/scripts/analyze_cpl282_interim.py" \
  --interim-root "$interim" --interim-selection "$interim_selection" \
  --prior-root "$v187" --prior-selection "$panel" --amendment "$amendment" \
  --output "$interim/analysis_interim282.json" \
  > "$interim/analysis_interim282.stdout.json"
date -Is > "$interim/completed_at.txt"
printf 'ObjectNav cpl interim216 + prior66 = paired all-scene interim282: PASS\n'
