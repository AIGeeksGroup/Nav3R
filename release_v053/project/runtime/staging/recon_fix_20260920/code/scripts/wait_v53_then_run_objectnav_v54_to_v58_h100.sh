#!/usr/bin/env bash
set -euo pipefail

upstream_pid="${1:?usage: wait_v53_then_run_objectnav_v54_to_v58_h100.sh V53_WATCHER_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
v53="$runtime/ptv3/objectnav_v53_mtu3d_ranker_bridge_oof5_three_seed_20260817/oof_three_seed_report.json"
state="$runtime/objectnav_hm3d_v2/v54_to_v58_orchestration_20260817"
mkdir -p "$state"

while kill -0 "$upstream_pid" 2>/dev/null; do
  printf '%s waiting_for_v53_oof_gate\n' "$(date --iso-8601=seconds)"
  sleep 60
done

test -s "$v53"
"$python" - "$v53" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("status") != "pass":
    raise SystemExit("ObjectNav deployment refused: v53 OOF bridge gate failed")
PY

bash "$code/scripts/launch_objectnav_v54_v55_deploy_three_seed_h100.sh" \
  >"$state/v54_v55_deploy.log" 2>&1
touch "$state/v54_v55_deploy.pass"

OBJECTNAV_V56_SELECTION_GPU=3 \
  bash "$code/scripts/prepare_objectnav_v56_dev12_scene_disjoint_h100.sh" \
  >"$state/v56_prepare_dev12.log" 2>&1
touch "$state/v56_prepare_dev12.pass"

bash "$code/scripts/run_objectnav_v56_v44_two_scene_pilot_h100.sh" \
  >"$state/v56_two_scene_pilot.log" 2>&1
touch "$state/v56_two_scene_pilot.pass"

bash "$code/scripts/run_objectnav_v57_v44_remaining10_and_gate_h100.sh" \
  >"$state/v57_remaining10.log" 2>&1
touch "$state/v57_dev12_gate.pass"

bash "$code/scripts/run_objectnav_v58_v44_formal386_h100.sh" \
  >"$state/v58_formal386.log" 2>&1
touch "$state/v58_formal386.pass"

printf 'ObjectNav v54-v58 causal deployment, dev12, and formal386: PASS\n'
