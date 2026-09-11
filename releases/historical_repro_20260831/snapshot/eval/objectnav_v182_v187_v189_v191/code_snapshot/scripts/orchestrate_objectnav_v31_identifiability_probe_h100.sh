#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
state="$root/runtime/orchestration_v31_identifiability_20260816"
output="$root/runtime/ptv3/objectnav_v31_identifiability_probe_20260816"
mkdir -p "$state" "$output/logs"

if [[ -s "$state/pass.json" || -s "$state/fail.json" ]]; then
  exit 0
fi

# The three PIDs are diagnostic v30 jobs already in flight.  They are allowed
# to finish, but no v31 navigation pilot is started by this script.
for pid in "$@"; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 20
  done
done

# Do not take a GPU that another user or a newly launched job acquired while
# this watcher was waiting.
while [[ -n "$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d')" ]]; do
  sleep 20
done

export OBJECTNAV_V31_TRAIN_ROOT="$output"
export OBJECTNAV_V31_TRAIN_STEPS=600
bash "$code/scripts/run_train_online_candidate_v31_ggf_h100.sh" 42 3 \
  >"$output/logs/seed42.log" 2>&1

python_bin="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
"$python_bin" - "$output/seed42/training_report.json" "$state" <<'PY'
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
state = Path(sys.argv[2])
report = json.loads(report_path.read_text(encoding="utf-8"))
selection = report["selection_metrics"]
strict = selection["causal_gate"].get("strict_point_use_gate", {})
passed = bool(selection["causal_gate"].get("passed")) and bool(strict.get("passed"))
payload = {
    "schema": "nav3r-objectnav-v31-identifiability-probe/v1",
    "status": "pass" if passed else "fail",
    "formal_navigation_launched": False,
    "seed": 42,
    "steps": 600,
    "training_report": str(report_path),
    "selection_causal_gate": selection["causal_gate"],
    "paired_causal_effects": selection.get("paired_causal_effects"),
    "frozen_mtu3d_state_bitwise_unchanged": report.get(
        "frozen_mtu3d_state_bitwise_unchanged"
    ),
}
target = state / ("pass.json" if passed else "fail.json")
target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY
