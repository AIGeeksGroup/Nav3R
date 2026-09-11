#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$cpl/selections/v187_cpl_smoke2.json"
missing_tool="$cpl/scripts/cpl_missing_indices.py"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901"
reference="$smoke/same_device_zero_reference"

test -f "$reference/completed_at.txt"
test -f "$smoke/smoke_audit.json"
cp "$cpl/protocol/preregistration_amendment_r6_same_state_zero_gate.json" "$smoke/"

missing="$($python "$missing_tool" --selection "$selection" \
  --condition-root "$reference/baseline" --indices 0-1 \
  --summary "$reference/baseline_final_identity_audit.json")"
test -z "$missing"

mapfile -t records < <(find "$reference/baseline" -type f -name 'records_*.jsonl' | sort)
test "${#records[@]}" -ge 1

chain_args=(--selection "$selection" --indices 0-1
  --expected-control-mode none --expected-policy mtu3d_baseline
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
  --minimum-zplusm-acceptance 0.0
  --output "$reference/baseline_chain_audit.json")
video_args=()
for record in "${records[@]}"; do
  chain_args+=(--record "$record")
  video_args+=(--record "$record")
done

"$python" "$cpl/code/scripts/audit_objectnav_v26_ggf_chain.py" "${chain_args[@]}"
"$python" "$cpl/code/scripts/audit_navigation_videos_v30.py" \
  "${video_args[@]}" --output "$reference/baseline_video_audit.json"

"$python" "$cpl/scripts/audit_cpl_smoke.py" --root "$smoke" \
  --selection "$selection" --ptv3-zero-baseline-root "$reference" \
  --zero-gate same_state --output "$smoke/smoke_audit_causal_same_state.json"
date -Is > "$smoke/same_device_zero_audit_completed_at.txt"
printf 'ObjectNav cpl smoke same-device PTv3-zero audit: PASS\n'
