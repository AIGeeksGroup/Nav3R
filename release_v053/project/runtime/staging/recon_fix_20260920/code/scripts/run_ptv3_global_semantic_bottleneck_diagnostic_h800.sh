#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
PREFIX="ptv3_global_semantic_bottleneck_diagnostic_r1"
LOCK="${STATUS_ROOT}/${PREFIX}.lock"
PID_FILE="${STATUS_ROOT}/${PREFIX}.pid"
RESULT="${STATUS_ROOT}/${PREFIX}.json"
LOG="${STATUS_ROOT}/${PREFIX}.log"
SOURCE_DIAGNOSTIC="${STATUS_ROOT}/ptv3_global_semantic_noappend_diagnostic_r1.json"
TRAIN_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"
PREFLIGHT="${STATUS_ROOT}/ptv3_multiwindow_interface_preflight_canonicalref_stride4_v2.json"

mkdir -p "${STATUS_ROOT}"
[[ ! -s "${RESULT}" ]] || { echo "${PREFIX}_already_complete"; exit 0; }
mkdir "${LOCK}" 2>/dev/null || { echo "${PREFIX}_already_running"; exit 0; }
trap 'rmdir "${LOCK}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"
exec > >(tee -a "${LOG}") 2>&1
cd "${PROJECT_ROOT}"

"${PYTHON}" - "${SOURCE_DIAGNOSTIC}" <<'PY'
import json
import sys

r = json.load(open(sys.argv[1]))
assert r["status"] == "diagnostic_complete"
assert r["next_formal_split_must_be_fresh"] is True
assert len(r["rows"]) == 3
print("bottleneck_diagnostic_source_verified")
PY

run_trial() {
  local name="$1" gpu="$2" width="$3"
  env \
    PTV3_TRAIN_RECON_ROOT="${TRAIN_ROOT}" \
    PTV3_VALIDATION_RECON_ROOT="${VAL_ROOT}" \
    PTV3_CORRECTED_INTERFACE_PREFLIGHT="${PREFLIGHT}" \
    PTV3_OPT_TRIAL_NAME="${name}" \
    PTV3_OPT_GPU_INDEX="${gpu}" \
    PTV3_OPT_SEED=42 \
    PTV3_OPT_STEPS=2176 \
    PTV3_OPT_EVAL_EVERY=544 \
    PTV3_OPT_TRAIN_DECISIONS=128 \
    PTV3_OPT_SELECTION_DECISIONS=32 \
    PTV3_OPT_CALIBRATION_DECISIONS=32 \
    PTV3_OPT_CHECKPOINT_SELECTION_OBJECTIVE=loss_then_accuracy \
    PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_VALIDATION_DECISION_OFFSET=128 \
    PTV3_OPT_POINT_TOKEN_COUNT=256 \
    PTV3_OPT_ENABLE_GLOBAL_SEMANTIC_RESIDUAL=1 \
    PTV3_OPT_GLOBAL_SEMANTIC_GROUND_ONLY=1 \
    PTV3_OPT_GLOBAL_SEMANTIC_BOTTLENECK_SIZE="${width}" \
    PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=0 \
    PTV3_OPT_DISABLE_POINT_MEMORY_APPEND=1 \
    PTV3_OPT_POINT_ABLATION=full \
    PTV3_OPT_INITIAL_FUSION_SCALE=0.35 \
    PTV3_OPT_RAW_AUX_WEIGHT=1.0 \
    PTV3_OPT_ADAPTER_LR=3e-4 \
    PTV3_OPT_GATE_LR=1e-3 \
    PTV3_OPT_GROUND_LISTWISE_WEIGHT=0.25 \
    PTV3_OPT_GROUND_BCE_WEIGHT=1.0 \
    PTV3_OPT_DECISION_LOSS_WEIGHT=1.0 \
    PTV3_OPT_SKIP_SMOKE_GATE=1 \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh
}

run_trial global_semantic_v2_bottleneck_diag_b32_seed42 0 32 & P0=$!
run_trial global_semantic_v2_bottleneck_diag_b64_seed42 1 64 & P1=$!
run_trial global_semantic_v2_bottleneck_diag_b128_seed42 2 128 & P2=$!
FAILED=0
for pid in "${P0}" "${P1}" "${P2}"; do wait "${pid}" || FAILED=1; done
[[ "${FAILED}" == "0" ]] || { echo "${PREFIX}_trial_failed"; exit 8; }

"${PYTHON}" - "${RESULT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path("runtime/ptv3/optimized_v3_trials")
specs = [
    ("global_semantic_v2_bottleneck_diag_b32_seed42", 32),
    ("global_semantic_v2_bottleneck_diag_b64_seed42", 64),
    ("global_semantic_v2_bottleneck_diag_b128_seed42", 128),
]
rows = []
for name, width in specs:
    r = json.load((root / name / "result.json").open())
    assert r["status"] == "passed"
    assert r["global_semantic_bottleneck_size"] == width
    assert r["global_semantic_residual_audit"]["bottleneck_size"] == width
    assert r["point_memory_append_enabled"] is False
    assert r["global_semantic_ground_only"] is True
    assert r["validation_decision_offset"] == 128
    assert r["train_decision_count"] == 2176
    assert r["selection_decision_count"] == 544
    assert r["calibration_decision_count"] == 544
    assert r["validation_decision_count"] == 320
    assert not r["frozen_gradient_seen"]
    assert r["navigation_parameters_bitwise_unchanged"]
    assert r["sonata_backbone_parameters_bitwise_unchanged"]
    baseline = r["best_validation"]["aggregate"]["baseline"]
    fused = r["best_validation"]["aggregate"]["fused"]
    uncalibrated = r["uncalibrated_final_validation"]["aggregate"]["fused"]
    assert fused["joint_accuracy"] == uncalibrated["joint_accuracy"]
    assert fused["mean_loss"] <= uncalibrated["mean_loss"] + 1e-7
    rows.append({
        "name": name,
        "bottleneck_size": width,
        "best_step": r["best_step"],
        "baseline": baseline,
        "fused": fused,
        "joint_gain": fused["joint_accuracy"] - baseline["joint_accuracy"],
        "ground_gain": fused["ground_accuracy"] - baseline["ground_accuracy"],
        "loss_gain": baseline["mean_loss"] - fused["mean_loss"],
        "adapter": r["adapter"],
    })

payload = {
    "schema": "nav3r-ptv3-global-semantic-bottleneck-diagnostic/v1",
    "status": "diagnostic_complete",
    "metric_scope": "already_observed_third_split_architecture_diagnostic_not_delivery",
    "rows": rows,
    "selection_rule_for_next_formal": (
        "choose maximum joint_gain, then ground_gain, then loss_gain; "
        "run all delivery seeds on fresh offset192"
    ),
    "next_formal_split_must_be_fresh": True,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "${PREFIX}_complete"
