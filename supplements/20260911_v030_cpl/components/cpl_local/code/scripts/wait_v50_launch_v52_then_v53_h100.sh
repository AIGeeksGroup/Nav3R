#!/usr/bin/env bash
set -euo pipefail

v50_watcher_pid="${1:?usage: wait_v50_launch_v52_then_v53_h100.sh V50_WATCHER_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
v50="$runtime/ptv3/objectnav_v50_candidate_token_ranker_oof5_three_seed_20260817/oof_three_seed_report.json"
smoke_root="$runtime/ptv3/objectnav_v52_mtu3d_ranker_bridge_smoke250_20260817/seed42/fold0"

while kill -0 "$v50_watcher_pid" 2>/dev/null; do
  printf '%s waiting_for_v50_point_ranker_oof\n' "$(date --iso-8601=seconds)"
  sleep 60
done
test -s "$v50"
"$python" - "$v50" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("status") != "pass":
    raise SystemExit("v50 three-seed point-ranker OOF gate failed")
PY

mkdir -p "$smoke_root"
OBJECTNAV_V44_OUTPUT="$smoke_root" \
OBJECTNAV_V44_STEPS=250 \
OBJECTNAV_V44_SELECTION_INTERVAL=125 \
OBJECTNAV_V44_MAX_DECISIONS_PER_SCENE=5 \
OBJECTNAV_V44_FOLD_COUNT=5 \
  bash "$code/scripts/run_train_mtu3d_ptv3_ranker_fusion_v44_h100.sh" \
    42 3 0 >"$smoke_root/train.log" 2>&1

"$python" "$code/scripts/audit_mtu3d_ptv3_ranker_fusion_v52_smoke.py" \
  --report "$smoke_root/training_report.json" \
  --output "$smoke_root/smoke_audit.json"

bash "$code/scripts/launch_mtu3d_ptv3_ranker_fusion_v53_oof15_h100.sh"
