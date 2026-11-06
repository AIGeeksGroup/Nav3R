#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
LOCK="${STATUS_ROOT}/ptv3_global_semantic_delivery_v2_b64_noappend_confirmatory4.lock"
PID_FILE="${STATUS_ROOT}/ptv3_global_semantic_delivery_v2_b64_noappend_confirmatory4.pid"
RESULT="${STATUS_ROOT}/ptv3_global_semantic_delivery_v2_b64_noappend_confirmatory4.json"
LOG="${STATUS_ROOT}/ptv3_global_semantic_delivery_v2_b64_noappend_confirmatory4.log"
DIAGNOSTIC="${STATUS_ROOT}/ptv3_global_semantic_bottleneck_diagnostic_r1.json"
REFERENCE="${RUNTIME_ROOT}/optimized_v3_trials/global_semantic_v2_bottleneck_diag_b64_seed42/result.json"
TRAIN_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_ROOT="${RUNTIME_ROOT}/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"
PREFLIGHT="${STATUS_ROOT}/ptv3_multiwindow_interface_preflight_canonicalref_stride4_v2.json"

mkdir -p "${STATUS_ROOT}"
[[ ! -s "${RESULT}" ]] || { echo "global_semantic_delivery_v2_already_complete"; exit 0; }
mkdir "${LOCK}" 2>/dev/null || { echo "global_semantic_delivery_v2_already_running"; exit 0; }
trap 'rmdir "${LOCK}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"
exec > >(tee -a "${LOG}") 2>&1
cd "${PROJECT_ROOT}"

"${PYTHON}" - "${DIAGNOSTIC}" "${REFERENCE}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

d = json.load(open(sys.argv[1]))
assert d["status"] == "diagnostic_complete"
assert d["next_formal_split_must_be_fresh"] is True
selected = max(
    d["rows"],
    key=lambda row: (row["joint_gain"], row["ground_gain"], row["loss_gain"]),
)
assert selected["bottleneck_size"] == 64

r = json.load(open(sys.argv[2]))
assert r["status"] == "passed"
assert r["global_semantic_ground_only"] is True
assert r["global_semantic_bottleneck_size"] == 64
assert r["point_memory_append_enabled"] is False
assert r["train_decision_count"] == 2176
assert r["selection_decision_count"] == 544
assert r["calibration_decision_count"] == 544
assert r["validation_decision_count"] == 320
assert r["validation_decision_offset"] == 128
assert r["validation_split_audit"]["preceding_diagnostic_split_disjoint"] is True
assert len(r["validation_scenes"]) == 5
assert all(scene["sample_identity_sha256"] for scene in r["validation_scenes"])
assert r["decision_split_audit"]["final_heldout_used_for_checkpoint_selection"] is False
assert r["decision_split_audit"]["final_heldout_used_for_calibration_fit"] is False
assert r["logit_calibration"]["enabled"] is True
assert r["logit_calibration"]["argmax_preserving"] is True
assert r["best_validation"]["aggregate"]["fused"]["joint_accuracy"] == r[
    "uncalibrated_final_validation"
]["aggregate"]["fused"]["joint_accuracy"]
assert r["best_validation"]["aggregate"]["fused"]["mean_loss"] <= r[
    "uncalibrated_final_validation"
]["aggregate"]["fused"]["mean_loss"] + 1e-7
for source, recorded in (
    ("scripts/train_ptv3_mtu3d_real_ovon_l40s.py", r["implementation"]["training_source_sha256"]),
    ("nav3r/integration/mtu3d_ptv3_bridge.py", r["implementation"]["bridge_source_sha256"]),
):
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    assert digest == recorded, (source, digest, recorded)
print("global_semantic_delivery_v2_retrofit_verified")
PY

run_trial() {
  local name="$1" gpu="$2" seed="$3" ablation="$4"
  env \
    PTV3_TRAIN_RECON_ROOT="${TRAIN_ROOT}" \
    PTV3_VALIDATION_RECON_ROOT="${VAL_ROOT}" \
    PTV3_CORRECTED_INTERFACE_PREFLIGHT="${PREFLIGHT}" \
    PTV3_OPT_TRIAL_NAME="${name}" \
    PTV3_OPT_GPU_INDEX="${gpu}" \
    PTV3_OPT_SEED="${seed}" \
    PTV3_OPT_STEPS=2176 \
    PTV3_OPT_EVAL_EVERY=544 \
    PTV3_OPT_TRAIN_DECISIONS=128 \
    PTV3_OPT_SELECTION_DECISIONS=32 \
    PTV3_OPT_CALIBRATION_DECISIONS=32 \
    PTV3_OPT_CHECKPOINT_SELECTION_OBJECTIVE=loss_then_accuracy \
    PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_VALIDATION_DECISION_OFFSET=192 \
    PTV3_OPT_POINT_TOKEN_COUNT=256 \
    PTV3_OPT_ENABLE_GLOBAL_SEMANTIC_RESIDUAL=1 \
    PTV3_OPT_GLOBAL_SEMANTIC_GROUND_ONLY=1 \
    PTV3_OPT_GLOBAL_SEMANTIC_BOTTLENECK_SIZE=64 \
    PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=0 \
    PTV3_OPT_DISABLE_POINT_MEMORY_APPEND=1 \
    PTV3_OPT_POINT_ABLATION="${ablation}" \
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

run_trial global_semantic_v2_b64_noappend_confirmatory4_seed42 0 42 full & P0=$!
run_trial global_semantic_v2_b64_noappend_confirmatory4_seed123 1 123 full & P1=$!
run_trial global_semantic_v2_b64_noappend_confirmatory4_seed777 2 777 full & P2=$!
run_trial global_semantic_v2_b64_noappend_confirmatory4_no_point_seed42 3 42 no_point_signal & P3=$!
FAILED=0
for pid in "${P0}" "${P1}" "${P2}" "${P3}"; do wait "${pid}" || FAILED=1; done
[[ "${FAILED}" == "0" ]] || { echo "global_semantic_delivery_v2_trial_failed"; exit 8; }

"${PYTHON}" - "${RESULT}" <<'PY'
import json
import math
import statistics
import sys
from pathlib import Path

root = Path("runtime/ptv3/optimized_v3_trials")
full_names = [
    "global_semantic_v2_b64_noappend_confirmatory4_seed42",
    "global_semantic_v2_b64_noappend_confirmatory4_seed123",
    "global_semantic_v2_b64_noappend_confirmatory4_seed777",
]
no_point_name = "global_semantic_v2_b64_noappend_confirmatory4_no_point_seed42"

def load_checked(name):
    result = json.load((root / name / "result.json").open())
    assert result["status"] == "passed"
    assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
    assert not result["frozen_gradient_seen"]
    assert result["navigation_parameters_bitwise_unchanged"]
    assert result["sonata_backbone_parameters_bitwise_unchanged"]
    split = result["decision_split_audit"]
    assert result["checkpoint_selection_objective"] == "loss_then_accuracy"
    assert result["global_semantic_ground_only"] is True
    assert result["global_semantic_bottleneck_size"] == 64
    assert result["point_memory_append_enabled"] is False
    assert result["train_decision_count"] == 2176
    assert result["selection_decision_count"] == 544
    assert result["calibration_decision_count"] == 544
    assert result["validation_decision_count"] == 320
    assert result["validation_decision_offset"] == 192
    validation_split = result["validation_split_audit"]
    assert validation_split["balanced_prefix_reserved"] == 192
    assert validation_split["reported_decisions_per_scene"] == 64
    assert validation_split["preceding_diagnostic_split_disjoint"] is True
    assert len(result["validation_scenes"]) == 5
    assert len({scene["sample_identity_sha256"] for scene in result["validation_scenes"]}) == 5
    assert split["checkpoint_selection_source"] == "disjoint_training_scene_decisions"
    assert split["final_heldout_used_for_checkpoint_selection"] is False
    assert split["final_heldout_used_for_calibration_fit"] is False
    assert split["within_training_scene_splits_disjoint"] is True
    calibration = result["logit_calibration"]
    assert calibration["enabled"] is True and calibration["argmax_preserving"] is True
    calibrated = result["best_validation"]["aggregate"]["fused"]
    uncalibrated = result["uncalibrated_final_validation"]["aggregate"]["fused"]
    for metric in ("ground_accuracy", "decision_accuracy", "joint_accuracy"):
        assert calibrated[metric] == uncalibrated[metric]
    assert calibrated["mean_loss"] <= uncalibrated["mean_loss"] + 1e-7
    for record in result["best_validation"]["records"]:
        assert record["fused"]["decision_prediction"] == record["baseline"]["decision_prediction"]
    return result

full = [load_checked(name) for name in full_names]
no_point = load_checked(no_point_name)
rows = []
for name, result in zip(full_names, full):
    baseline = result["best_validation"]["aggregate"]["baseline"]
    fused = result["best_validation"]["aggregate"]["fused"]
    rows.append({
        "name": name,
        "seed": result["seed"],
        "best_step": result["best_step"],
        "baseline": baseline,
        "fused": fused,
        "uncalibrated_fused": result["uncalibrated_final_validation"]["aggregate"]["fused"],
        "logit_calibration": result["logit_calibration"],
        "adapter": result["adapter"],
    })

joint_gains = [row["fused"]["joint_accuracy"] - row["baseline"]["joint_accuracy"] for row in rows]
loss_gains = [row["baseline"]["mean_loss"] - row["fused"]["mean_loss"] for row in rows]
mean_joint_gain = statistics.mean(joint_gains)
mean_loss_gain = statistics.mean(loss_gains)
positive_joint_seeds = sum(value > 0 for value in joint_gains)
loss_nonworse_seeds = sum(value >= -1e-4 for value in loss_gains)
no_point_baseline = no_point["best_validation"]["aggregate"]["baseline"]
no_point_fused = no_point["best_validation"]["aggregate"]["fused"]
no_point_joint_delta = no_point_fused["joint_accuracy"] - no_point_baseline["joint_accuracy"]

acceptance = {
    "mean_joint_gain_at_least_1pp": mean_joint_gain >= 0.01,
    "positive_joint_gain_in_at_least_2_of_3_seeds": positive_joint_seeds >= 2,
    "mean_loss_not_worse": mean_loss_gain >= -1e-4,
    "loss_nonworse_in_at_least_2_of_3_seeds": loss_nonworse_seeds >= 2,
    "no_point_joint_returns_to_baseline": abs(no_point_joint_delta) <= 1e-12,
    "all_integrity_gates_passed": True,
}
payload = {
    "schema": "nav3r-ptv3-global-semantic-delivery/v2",
    "status": "accepted" if all(acceptance.values()) else "needs_optimization",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "full_seed_rows": rows,
    "no_point": {
        "baseline": no_point_baseline,
        "fused": no_point_fused,
        "logit_calibration": no_point["logit_calibration"],
    },
    "aggregate": {
        "mean_joint_gain": mean_joint_gain,
        "mean_loss_gain": mean_loss_gain,
        "positive_joint_seeds": positive_joint_seeds,
        "loss_nonworse_seeds": loss_nonworse_seeds,
    },
    "acceptance": acceptance,
    "architecture": "bottleneck64_explicit_global_scene_semantic_grounding_only_noappend_frozen_mtu3d_decision",
    "global_semantic_bottleneck_size": 64,
    "point_memory_append_enabled": False,
    "validation_decision_offset": 192,
    "fresh_confirmatory_split": True,
    "sr_spl_claim_allowed": False,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "global_semantic_delivery_v2_complete"
