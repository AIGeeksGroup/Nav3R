#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
pilot="${OBJECTNAV_V30_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/pilot_candidate_local_v30_strict_20260816}"

test -s "$selection"
test -s "$placeholder"
mkdir -p "$pilot/logs"
OBJECTNAV_V26_EVAL_ROOT="$pilot" \
  bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
    mtu3d_baseline "$placeholder" 6 0,1 baseline \
    >"$pilot/logs/baseline.log" 2>&1

records=("$pilot/baseline"/records_*.jsonl)
if [[ ${#records[@]} -ne 1 ]]; then
  printf 'baseline pilot must produce exactly one record file\n' >&2
  exit 2
fi
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${records[0]}" --indices 0,1 \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --output "$pilot/baseline_chain_audit.json"
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${records[0]}" --output "$pilot/baseline_video_audit.json"
printf 'ObjectNav v30 two-episode baseline pilot: PASS\n'
