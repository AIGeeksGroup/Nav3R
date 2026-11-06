#!/usr/bin/env bash
set -euo pipefail

# Three-seed causal confirmation for the selected multi-window token setting.
# Up to four H800s are used concurrently.  The fifth (position-shuffle) job is
# queued only after GPU3's no-point control finishes, so this launcher never
# exceeds the user's four-GPU limit.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME="$ROOT/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-$RUNTIME/conda_env/bin/python}"
STATUS_ROOT="$RUNTIME/status"
TAG="${PTV3_MULTIWINDOW_TAG:-stride4_v2}"
PREFIX="${PTV3_MULTIWINDOW_FORMAL_PREFIX:-multiwin_formal_v1}"
SELECTION="${PTV3_MULTIWINDOW_SELECTION:-$STATUS_ROOT/ptv3_multiwindow_selected_config_${TAG}.json}"
PREFLIGHT="$STATUS_ROOT/ptv3_multiwindow_interface_preflight_${TAG}.json"
TRAIN_ROOT="${PTV3_MULTIWINDOW_TRAIN_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_17train/scans_train}"
VAL_ROOT="${PTV3_MULTIWINDOW_VALIDATION_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_5val/scans_train}"
SMOKE_RESULT="${PTV3_MULTIWINDOW_SMOKE_RESULT:-$RUNTIME/optimized_v3_trials/multiwin_v1_smoke/result.json}"
LOCK="$STATUS_ROOT/ptv3_multiwindow_formal_panel_${TAG}.lock"
SUMMARY="$STATUS_ROOT/ptv3_multiwindow_formal_panel_${TAG}.json"

cd "$ROOT"
mkdir -p "$STATUS_ROOT"
if [[ -s "$SUMMARY" ]]; then
  echo "multiwindow_formal_panel_already_complete"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "multiwindow_formal_panel_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

mapfile -t CONFIG < <("$PYTHON" - "$SELECTION" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["status"] == "selected" and d["formal_multiseed_allowed"] is True
hp=d["top_candidates"][0]["hyperparameters"] if "hyperparameters" not in d else d["hyperparameters"]
# The selected fields are also promoted to the root by the selector.
print(d["initial_fusion_scale"])
print(d["raw_fused_aux_loss_weight"])
print(d["adapter_lr"])
print(d["gate_lr"])
print(hp["ground_bce_loss_weight"])
print(hp["ground_listwise_loss_weight"])
print(hp["decision_loss_weight"])
print(hp["point_token_count"])
print(d["calibrated_fusion_scale"])
PY
)
INITIAL_SCALE="${CONFIG[0]}"
RAW_AUX="${CONFIG[1]}"
ADAPTER_LR="${CONFIG[2]}"
GATE_LR="${CONFIG[3]}"
GROUND_BCE="${CONFIG[4]}"
GROUND_LISTWISE="${CONFIG[5]}"
DECISION_WEIGHT="${CONFIG[6]}"
TOKENS="${CONFIG[7]}"
CALIBRATED_SCALE="${CONFIG[8]}"

common_env=(
  PTV3_TRAIN_RECON_ROOT="$TRAIN_ROOT"
  PTV3_VALIDATION_RECON_ROOT="$VAL_ROOT"
  PTV3_CORRECTED_INTERFACE_PREFLIGHT="$PREFLIGHT"
  PTV3_OPT_SMOKE_RESULT="$SMOKE_RESULT"
  PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=1
  PTV3_OPT_INITIAL_FUSION_SCALE="$INITIAL_SCALE"
  PTV3_OPT_RAW_AUX_WEIGHT="$RAW_AUX"
  PTV3_OPT_ADAPTER_LR="$ADAPTER_LR"
  PTV3_OPT_GATE_LR="$GATE_LR"
  PTV3_OPT_GROUND_BCE_WEIGHT="$GROUND_BCE"
  PTV3_OPT_GROUND_LISTWISE_WEIGHT="$GROUND_LISTWISE"
  PTV3_OPT_DECISION_LOSS_WEIGHT="$DECISION_WEIGHT"
  PTV3_OPT_POINT_TOKEN_COUNT="$TOKENS"
  PTV3_OPT_STEPS=1088
  PTV3_OPT_EVAL_EVERY=272
  PTV3_OPT_TRAIN_DECISIONS=64
  PTV3_OPT_VALIDATION_DECISIONS=64
  PTV3_IDLE_CONFIRM_SECONDS=31
)

run_trial() {
  local name="$1" gpu="$2" seed="$3" ablation="$4"
  env "${common_env[@]}" PTV3_OPT_TRIAL_NAME="$name" \
    PTV3_OPT_GPU_INDEX="$gpu" PTV3_OPT_SEED="$seed" \
    PTV3_OPT_POINT_ABLATION="$ablation" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh
}

names=(
  "${PREFIX}_full_seed42"
  "${PREFIX}_full_seed123"
  "${PREFIX}_full_seed777"
  "${PREFIX}_no_point_seed42"
  "${PREFIX}_shuffled_seed42"
)
run_trial "${names[0]}" 0 42 full & p0=$!
run_trial "${names[1]}" 1 123 full & p1=$!
run_trial "${names[2]}" 2 777 full & p2=$!
run_trial "${names[3]}" 3 42 no_point_signal & p3=$!
wait "$p0" "$p1" "$p2" "$p3"
run_trial "${names[4]}" 3 42 shuffled_positions

"$PYTHON" - "$SUMMARY" "$RUNTIME/optimized_v3_trials" "$CALIBRATED_SCALE" "${names[@]}" <<'PY'
import json,statistics,sys
from pathlib import Path

summary,root=map(Path,sys.argv[1:3])
scale=float(sys.argv[3]); names=sys.argv[4:]
results={name:json.loads((root/name/"result.json").read_text()) for name in names}
for result in results.values():
    assert result["status"] == "passed"
    assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
    assert not result["frozen_gradient_seen"]
    assert result["navigation_parameters_bitwise_unchanged"]
    assert result["sonata_backbone_parameters_bitwise_unchanged"]

def at_scale(result):
    key=min(result["fusion_scale_sweep"],key=lambda x:abs(float(x)-scale))
    assert abs(float(key)-scale) < 1e-8
    return result["fusion_scale_sweep"][key]["aggregate"]["fused"]

full=[at_scale(results[name]) for name in names[:3]]
baseline=results[names[0]]["best_validation"]["aggregate"]["baseline"]
no_point=at_scale(results[names[3]])
shuffled=at_scale(results[names[4]])
keys=("mean_loss","ground_accuracy","decision_accuracy","joint_accuracy")
mean={key:statistics.mean(item[key] for item in full) for key in keys}
delta={key:mean[key]-baseline[key] for key in keys}
seed42=full[0]
gates={
  "mean_joint_gain_ge_0.05":delta["joint_accuracy"] >= 0.05,
  "mean_loss_improves_by_0.01":delta["mean_loss"] <= -0.01,
  "all_three_seeds_joint_improve":all(item["joint_accuracy"] > baseline["joint_accuracy"] for item in full),
  "seed42_beats_no_point_by_0.03":seed42["joint_accuracy"]-no_point["joint_accuracy"] >= 0.03,
  "seed42_beats_shuffled_by_0.02":seed42["joint_accuracy"]-shuffled["joint_accuracy"] >= 0.02,
}
payload={
  "schema":"nav3r-ptv3-multiwindow-formal-causal-panel/v1",
  "status":"passed" if all(gates.values()) else "insufficient_improvement",
  "metric_scope":"offline_heldout_ovon_not_closed_loop_navigation",
  "calibrated_fusion_scale":scale,
  "baseline":baseline,
  "full_seed_metrics":full,
  "full_three_seed_mean":mean,
  "full_mean_minus_baseline":delta,
  "no_point_seed42":no_point,
  "shuffled_positions_seed42":shuffled,
  "causal_gates":gates,
  "selection_bias_note":"The same five validation scenes selected token resolution and evaluated the formal panel; this is not a fresh hyperparameter-blind test set.",
  "closed_loop_navigation_claim_allowed":False,
  "sr_spl_claim_allowed":False,
}
summary.write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY
echo "multiwindow_formal_panel_complete"
