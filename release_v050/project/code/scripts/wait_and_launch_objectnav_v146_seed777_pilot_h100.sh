#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
gate="$runtime/ptv3/objectnav_v142_seed777_userapproved_v129_fusion_20260818"
package="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818"
pilot="$runtime/objectnav_hm3d_v2/v144_seed777_two_scene_pilot_20260818"
state="$runtime/orchestration/objectnav_v146_seed777_pilot_20260818"
mkdir -p "$state"

if [[ "${OBJECTNAV_V146_CHILD:-0}" != "1" ]]; then
  if [[ -s "$state/pid" ]] && kill -0 "$(<"$state/pid")" 2>/dev/null; then
    printf 'v146 waiter already running as pid %s\n' "$(<"$state/pid")"
    exit 0
  fi
  (
    export OBJECTNAV_V146_CHILD=1
    exec bash "$0"
  ) >"$state/run.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "$pid" >"$state/pid"
  printf 'launched v146 seed777 package/pilot waiter as pid %s\n' "$pid"
  exit 0
fi

while true; do
  if [[ -s "$gate/training_report.json" ]]; then break; fi
  if [[ -s "$gate/pid" ]] && kill -0 "$(<"$gate/pid")" 2>/dev/null; then
    sleep 30
    continue
  fi
  printf 'v146 refused: v142 exited without training_report.json\n' >&2
  exit 3
done

# Continue only for a full pass or the one explicitly approved discrete-
# navigation exception. Every other failed causal check stops here.
jq -e '
  .formal_hm3d_validation_touched == false and
  .formal_navigation_evaluation_eligible == true and
  ((.status == "phase1_ready" and .best_selection.strict_fusion_gate.passed == true) or
   (.status == "fail" and
    .best_selection.strict_fusion_gate.passed == false and
    ([.best_selection.strict_fusion_gate | to_entries[] | select(.key != "passed" and .value != true) | .key] | sort) == ["correct_loss_advantage_ci_low_above_zero_primary_controls", "correct_loss_below_frozen_mtu3d_baseline"]))
' "$gate/training_report.json" >/dev/null

bash "$code/scripts/package_objectnav_v143_seed777_userapproved_deploy_h100.sh" \
  >"$state/package.log" 2>&1
test -s "$package/deploy_manifest.json"

# This is deliberately still the two-scene anomaly stage. The untouched
# formal-360 selection is not referenced by either script.
bash "$code/scripts/run_objectnav_v144_seed777_two_scene_pilot_h100.sh" \
  >"$state/pilot.log" 2>&1
test -s "$pilot/v144_two_scene_causality_audit.json"
jq -e '.status == "pass"' "$pilot/v144_two_scene_causality_audit.json" >/dev/null
printf 'ObjectNav v146 seed777 two-scene pilot orchestration: PASS\n'
