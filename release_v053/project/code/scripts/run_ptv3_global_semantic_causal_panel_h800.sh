#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
LOCK="${STATUS_ROOT}/ptv3_global_semantic_causal_panel_v1.lock"
RESULT="${STATUS_ROOT}/ptv3_global_semantic_causal_panel_v1.json"
LOG="${STATUS_ROOT}/ptv3_global_semantic_causal_panel_v1.log"
MAIN_PANEL="${STATUS_ROOT}/ptv3_global_semantic_panel_v1.json"
SMOKE="${RUNTIME_ROOT}/optimized_v3_trials/global_semantic_v1_smoke/result.json"
TRAIN_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"

mkdir -p "${STATUS_ROOT}"
[[ ! -s "${RESULT}" ]] || { echo "global_semantic_causal_panel_already_complete"; exit 0; }
mkdir "${LOCK}" 2>/dev/null || { echo "global_semantic_causal_panel_already_running"; exit 0; }
trap 'rmdir "${LOCK}" 2>/dev/null || true' EXIT
exec > >(tee -a "${LOG}") 2>&1
cd "${PROJECT_ROOT}"

"${PYTHON}" - "${MAIN_PANEL}" "${SMOKE}" <<'PY'
import json, sys
main = json.load(open(sys.argv[1]))
smoke = json.load(open(sys.argv[2]))
assert main["status"] == "complete"
assert smoke["status"] == "passed"
assert smoke["global_semantic_residual_enabled"] is True
assert not smoke["frozen_gradient_seen"]
assert smoke["navigation_parameters_bitwise_unchanged"]
assert smoke["sonata_backbone_parameters_bitwise_unchanged"]
print("global_semantic_causal_prerequisites_verified")
PY

run_ablation() {
  local name="$1" gpu="$2" mode="$3"
  env \
    PTV3_TRAIN_RECON_ROOT="${TRAIN_ROOT}" \
    PTV3_VALIDATION_RECON_ROOT="${VAL_ROOT}" \
    PTV3_OPT_TRIAL_NAME="${name}" \
    PTV3_OPT_GPU_INDEX="${gpu}" \
    PTV3_OPT_SEED=42 \
    PTV3_OPT_STEPS=1088 \
    PTV3_OPT_EVAL_EVERY=272 \
    PTV3_OPT_TRAIN_DECISIONS=64 \
    PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_POINT_TOKEN_COUNT=256 \
    PTV3_OPT_ENABLE_GLOBAL_SEMANTIC_RESIDUAL=1 \
    PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=0 \
    PTV3_OPT_POINT_ABLATION="${mode}" \
    PTV3_OPT_INITIAL_FUSION_SCALE=0.35 \
    PTV3_OPT_RAW_AUX_WEIGHT=1.0 \
    PTV3_OPT_ADAPTER_LR=3e-4 \
    PTV3_OPT_GATE_LR=1e-3 \
    PTV3_OPT_GROUND_LISTWISE_WEIGHT=0.25 \
    PTV3_OPT_GROUND_BCE_WEIGHT=1.0 \
    PTV3_OPT_DECISION_LOSS_WEIGHT=1.0 \
    PTV3_OPT_SMOKE_RESULT="${SMOKE}" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh
}

run_ablation global_semantic_v1_tok256_d64_no_point_signal 0 no_point_signal & P0=$!
run_ablation global_semantic_v1_tok256_d64_geometry_only 1 geometry_only & P1=$!
run_ablation global_semantic_v1_tok256_d64_shuffled_positions 2 shuffled_positions & P2=$!
FAILED=0
for pid in "${P0}" "${P1}" "${P2}"; do wait "${pid}" || FAILED=1; done
[[ "${FAILED}" == "0" ]] || { echo "global_semantic_causal_trial_failed"; exit 8; }

"${PYTHON}" - "${RESULT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path("runtime/ptv3/optimized_v3_trials")
names = [
    "global_semantic_v1_tok256_d64",
    "global_semantic_v1_tok256_d64_no_point_signal",
    "global_semantic_v1_tok256_d64_geometry_only",
    "global_semantic_v1_tok256_d64_shuffled_positions",
]
jobs = []
for name in names:
    d = json.load((root / name / "result.json").open())
    assert d["status"] == "passed"
    assert d["initial_repeat_max_abs_drift"] <= d["loss_selection_margin"]
    assert not d["frozen_gradient_seen"]
    assert d["navigation_parameters_bitwise_unchanged"]
    assert d["sonata_backbone_parameters_bitwise_unchanged"]
    jobs.append({
        "name": name,
        "point_ablation": d["point_ablation"],
        "learned_gate": d["best_validation"]["aggregate"],
        "fixed_scale_0_5": d["fusion_scale_sweep"]["0.5"]["aggregate"],
    })
payload = {
    "schema": "nav3r-ptv3-global-semantic-causal-panel/v1",
    "status": "complete",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "jobs": jobs,
    "sr_spl_claim_allowed": False,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "global_semantic_causal_panel_complete"
