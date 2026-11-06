#!/usr/bin/env bash
set -euo pipefail

# One official dev episode only.  This validates same-process exact-zero
# identity and is not an efficacy experiment.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
smoke="$runtime/objectnav_hm3d_v2/v152_shared_counterfactual_smoke_20260818"
output="$smoke/correct_seed777"
indices="1"

test -s "$selection"
test -s "$manifest"
adapter="$(jq -er '.adapter' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
test -s "$adapter"
test -s "$task_adapter"
mkdir -p "$smoke/logs"

OBJECTNAV_V26_EVAL_SELECTION="$selection" \
OBJECTNAV_V26_EVAL_ROOT="$output" \
OBJECTNAV_V26_POINT_CONTROL=none \
OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 \
  bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
    nav3r_zplusm_mtu3d "$adapter" 6 "$indices" rollout \
    >"$smoke/logs/correct_seed777.log" 2>&1

mapfile -t records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
[[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]

"$python" - "${records[0]}" "$smoke/shared_counterfactual_audit.json" <<'PY'
import json
import sys
from pathlib import Path

record_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
records = [json.loads(line) for line in record_path.read_text().splitlines() if line.strip()]
if len(records) != 1:
    raise RuntimeError(f"expected one smoke record, got {len(records)}")
audits = [
    row["details"].get("shared_counterfactual_audit_v152")
    for row in records[0]["decision_trace"]
]
if not audits or any(value is None for value in audits):
    raise RuntimeError("a v152 shared counterfactual audit is missing")
if not all(value.get("strict_zero_identity_passed") is True for value in audits):
    raise RuntimeError("same-process exact-zero identity failed")
hashes = [value["candidate_snapshot_sha256"] for value in audits]
payload = {
    "status": "passed",
    "schema": "nav3r-objectnav-v152-shared-counterfactual-smoke/v1",
    "episode_count": 1,
    "decision_count": len(audits),
    "strict_zero_identity_every_decision": True,
    "tolerance_used": False,
    "candidate_snapshot_sha256": hashes,
}
output_path.write_text(json.dumps(payload, indent=2) + "\n")
PY

printf 'ObjectNav v152 same-process counterfactual smoke: PASS\n'
