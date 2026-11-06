#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
PREFIX="ptv3_global_semantic_noappend_diagnostic_r1"
LOCK="${STATUS_ROOT}/${PREFIX}.lock"
PID_FILE="${STATUS_ROOT}/${PREFIX}.pid"
RESULT="${STATUS_ROOT}/${PREFIX}.json"
LOG="${STATUS_ROOT}/${PREFIX}.log"
SOURCE_PANEL="${STATUS_ROOT}/ptv3_global_semantic_delivery_v2_groundonly_expanded.json"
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

"${PYTHON}" - "${SOURCE_PANEL}" <<'PY'
import json
import sys

r = json.load(open(sys.argv[1]))
assert r["status"] == "needs_optimization"
assert r["acceptance"]["all_integrity_gates_passed"] is True
assert r["validation_decision_offset"] == 128
assert len(r["full_seed_rows"]) == 3
print("noappend_diagnostic_source_verified")
PY

run_trial() {
  local name="$1" gpu="$2" seed="$3" adapter="$4"
  env \
    PTV3_TRAIN_RECON_ROOT="${TRAIN_ROOT}" \
    PTV3_VALIDATION_RECON_ROOT="${VAL_ROOT}" \
    PTV3_CORRECTED_INTERFACE_PREFLIGHT="${PREFLIGHT}" \
    PTV3_OPT_TRIAL_NAME="${name}" \
    PTV3_OPT_GPU_INDEX="${gpu}" \
    PTV3_OPT_SEED="${seed}" \
    PTV3_OPT_STEPS=0 \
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
    PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=0 \
    PTV3_OPT_DISABLE_POINT_MEMORY_APPEND=1 \
    PTV3_OPT_POINT_ABLATION=full \
    PTV3_OPT_LOAD_ADAPTER="${adapter}" \
    PTV3_OPT_SKIP_SMOKE_GATE=1 \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh
}

run_trial global_semantic_v2_noappend_diag_seed42 0 42 "${RUNTIME_ROOT}/optimized_v3_trials/global_semantic_v2_groundonly_expanded_seed42/best_adapter.pt" & P0=$!
run_trial global_semantic_v2_noappend_diag_seed123 1 123 "${RUNTIME_ROOT}/optimized_v3_trials/global_semantic_v2_groundonly_expanded_seed123/best_adapter.pt" & P1=$!
run_trial global_semantic_v2_noappend_diag_seed777 2 777 "${RUNTIME_ROOT}/optimized_v3_trials/global_semantic_v2_groundonly_expanded_seed777/best_adapter.pt" & P2=$!
FAILED=0
for pid in "${P0}" "${P1}" "${P2}"; do wait "${pid}" || FAILED=1; done
[[ "${FAILED}" == "0" ]] || { echo "${PREFIX}_trial_failed"; exit 8; }

"${PYTHON}" - "${RESULT}" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path("runtime/ptv3/optimized_v3_trials")
names = [
    "global_semantic_v2_noappend_diag_seed42",
    "global_semantic_v2_noappend_diag_seed123",
    "global_semantic_v2_noappend_diag_seed777",
]
rows = []
for name in names:
    r = json.load((root / name / "result.json").open())
    assert r["status"] == "passed"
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
    calibrated = r["best_validation"]["aggregate"]["fused"]
    baseline = r["best_validation"]["aggregate"]["baseline"]
    uncalibrated = r["uncalibrated_final_validation"]["aggregate"]["fused"]
    assert calibrated["joint_accuracy"] == uncalibrated["joint_accuracy"]
    assert calibrated["mean_loss"] <= uncalibrated["mean_loss"] + 1e-7
    for record in r["best_validation"]["records"]:
        assert record["fused"]["decision_prediction"] == record["baseline"]["decision_prediction"]
    rows.append({
        "name": name,
        "seed": r["seed"],
        "baseline": baseline,
        "fused": calibrated,
        "joint_gain": calibrated["joint_accuracy"] - baseline["joint_accuracy"],
        "ground_gain": calibrated["ground_accuracy"] - baseline["ground_accuracy"],
        "loss_gain": baseline["mean_loss"] - calibrated["mean_loss"],
    })

payload = {
    "schema": "nav3r-ptv3-global-semantic-noappend-diagnostic/v1",
    "status": "diagnostic_complete",
    "metric_scope": "already_observed_third_split_diagnostic_not_delivery",
    "rows": rows,
    "aggregate": {
        "mean_joint_gain": statistics.mean(row["joint_gain"] for row in rows),
        "mean_ground_gain": statistics.mean(row["ground_gain"] for row in rows),
        "mean_loss_gain": statistics.mean(row["loss_gain"] for row in rows),
    },
    "next_formal_split_must_be_fresh": True,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "${PREFIX}_complete"
