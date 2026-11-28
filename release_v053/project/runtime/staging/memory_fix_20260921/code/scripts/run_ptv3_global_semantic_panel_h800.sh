#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
PANEL_LOCK="${STATUS_ROOT}/ptv3_global_semantic_panel_v1.lock"
PANEL_RESULT="${STATUS_ROOT}/ptv3_global_semantic_panel_v1.json"
PANEL_LOG="${STATUS_ROOT}/ptv3_global_semantic_panel_v1.log"
TRAIN_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"
SMOKE_NAME="global_semantic_v1_smoke"
SMOKE_RESULT="${RUNTIME_ROOT}/optimized_v3_trials/${SMOKE_NAME}/result.json"

mkdir -p "${STATUS_ROOT}"
if [[ -s "${PANEL_RESULT}" ]]; then
  echo "global_semantic_panel_already_complete"
  exit 0
fi
if ! mkdir "${PANEL_LOCK}" 2>/dev/null; then
  echo "global_semantic_panel_already_running"
  exit 0
fi
trap 'rmdir "${PANEL_LOCK}" 2>/dev/null || true' EXIT
exec > >(tee -a "${PANEL_LOG}") 2>&1
cd "${PROJECT_ROOT}"

COMMON_ENV=(
  "PTV3_TRAIN_RECON_ROOT=${TRAIN_ROOT}"
  "PTV3_VALIDATION_RECON_ROOT=${VAL_ROOT}"
  "PTV3_OPT_ENABLE_GLOBAL_SEMANTIC_RESIDUAL=1"
  "PTV3_OPT_INITIAL_FUSION_SCALE=0.35"
  "PTV3_OPT_RAW_AUX_WEIGHT=1.0"
  "PTV3_OPT_ADAPTER_LR=3e-4"
  "PTV3_OPT_GATE_LR=1e-3"
  "PTV3_OPT_GROUND_LISTWISE_WEIGHT=0.25"
  "PTV3_OPT_GROUND_BCE_WEIGHT=1.0"
  "PTV3_OPT_DECISION_LOSS_WEIGHT=1.0"
  "PTV3_OPT_VALIDATION_DECISIONS=64"
)

# A source-matched deterministic smoke is mandatory before spending four GPUs.
env "${COMMON_ENV[@]}" \
  PTV3_OPT_TRIAL_NAME="${SMOKE_NAME}" \
  PTV3_OPT_GPU_INDEX=0 \
  PTV3_OPT_STEPS=2 \
  PTV3_OPT_EVAL_EVERY=2 \
  PTV3_OPT_TRAIN_DECISIONS=2 \
  PTV3_OPT_VALIDATION_DECISIONS=4 \
  PTV3_OPT_POINT_TOKEN_COUNT=64 \
  PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=0 \
  PTV3_OPT_SKIP_SMOKE_GATE=1 \
  bash scripts/run_ptv3_optimized_v3_trial_h800.sh

"${PYTHON}" - "${SMOKE_RESULT}" \
  scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
  nav3r/integration/mtu3d_ptv3_bridge.py <<'PY'
import hashlib
import json
import sys
from pathlib import Path

result = json.load(open(sys.argv[1]))
assert result["status"] == "passed"
assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
assert not result["frozen_gradient_seen"]
assert result["navigation_parameters_bitwise_unchanged"]
assert result["sonata_backbone_parameters_bitwise_unchanged"]
assert result["global_semantic_residual_enabled"] is True

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

assert result["implementation"]["training_source_sha256"] == sha(sys.argv[2])
assert result["implementation"]["bridge_source_sha256"] == sha(sys.argv[3])
print("global_semantic_source_matched_smoke_passed")
PY

run_trial() {
  local name="$1" gpu="$2" tokens="$3" spatial="$4" decisions="$5" steps="$6"
  local spatial_tokens="$7" eval_every="$8"
  env "${COMMON_ENV[@]}" \
    PTV3_OPT_TRIAL_NAME="${name}" \
    PTV3_OPT_GPU_INDEX="${gpu}" \
    PTV3_OPT_STEPS="${steps}" \
    PTV3_OPT_EVAL_EVERY="${eval_every}" \
    PTV3_OPT_TRAIN_DECISIONS="${decisions}" \
    PTV3_OPT_POINT_TOKEN_COUNT="${tokens}" \
    PTV3_OPT_ENABLE_SPATIAL_RESIDUAL="${spatial}" \
    PTV3_OPT_SPATIAL_RESIDUAL_TOKEN_COUNT="${spatial_tokens}" \
    PTV3_OPT_SMOKE_RESULT="${SMOKE_RESULT}" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh
}

# Independent arms isolate token resolution, local geometry and data volume.
run_trial global_semantic_v1_tok64_d64 0 64 0 64 1088 0 272 &
P0=$!
run_trial global_semantic_v1_tok256_d64 1 256 0 64 1088 0 272 &
P1=$!
run_trial global_semantic_local_v1_tok64_sp2048_d64 2 64 1 64 1088 2048 272 &
P2=$!
run_trial global_semantic_local_v1_tok64_sp2048_d128 3 64 1 128 2176 2048 544 &
P3=$!

FAILED=0
for pid in "${P0}" "${P1}" "${P2}" "${P3}"; do
  wait "${pid}" || FAILED=1
done
[[ "${FAILED}" == "0" ]] || { echo "global_semantic_panel_trial_failed"; exit 8; }

"${PYTHON}" - "${PANEL_RESULT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path("runtime/ptv3/optimized_v3_trials")
names = [
    "global_semantic_v1_tok64_d64",
    "global_semantic_v1_tok256_d64",
    "global_semantic_local_v1_tok64_sp2048_d64",
    "global_semantic_local_v1_tok64_sp2048_d128",
]
jobs = []
for name in names:
    result_path = root / name / "result.json"
    result = json.load(result_path.open())
    assert result["status"] == "passed"
    assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
    assert not result["frozen_gradient_seen"]
    assert result["navigation_parameters_bitwise_unchanged"]
    assert result["sonata_backbone_parameters_bitwise_unchanged"]
    jobs.append({
        "name": name,
        "result": str(result_path.resolve()),
        "steps": result["steps"],
        "train_decision_count": result["train_decision_count"],
        "point_token_count": result["point_token_count"],
        "spatial_residual_token_count": result["spatial_residual_token_count"],
        "spatial_residual_enabled": result["spatial_residual_enabled"],
        "learned_gate": result["best_validation"]["aggregate"],
        "fixed_scale_0_5": result["fusion_scale_sweep"]["0.5"]["aggregate"],
        "semantic_gate": result.get("semantic_fusion_gate_selected_checkpoint"),
        "spatial_gate": result.get("spatial_fusion_gate_selected_checkpoint"),
    })
payload = {
    "schema": "nav3r-ptv3-global-semantic-panel/v1",
    "status": "complete",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "architecture": (
        "explicit_ptv3_global_scene_semantic_query_attention_with_independent_gates"
    ),
    "jobs": jobs,
    "sr_spl_claim_allowed": False,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "global_semantic_panel_complete"
