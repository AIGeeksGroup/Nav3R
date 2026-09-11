#!/usr/bin/env bash
set -euo pipefail

# Four-GPU token-resolution screen for the geometry-correct multi-window
# reconstructions.  A deterministic two-step smoke runs first; only then are
# the four independent token counts launched.  This is an offline OVON
# development panel, not a closed-loop SR/SPL evaluation.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME="$ROOT/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-$RUNTIME/conda_env/bin/python}"
STATUS_ROOT="$RUNTIME/status"
TAG="${PTV3_MULTIWINDOW_TAG:-stride4_v2}"
PREFIX="${PTV3_MULTIWINDOW_TRIAL_PREFIX:-multiwin_v1}"
BATCH_STATUS="${PTV3_MULTIWINDOW_BATCH_STATUS:-$STATUS_ROOT/zplusm_multiwindow_22scene_${TAG}.json}"
PREFLIGHT="$STATUS_ROOT/ptv3_multiwindow_interface_preflight_${TAG}.json"
TRAIN_ROOT="${PTV3_MULTIWINDOW_TRAIN_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_17train/scans_train}"
VAL_ROOT="${PTV3_MULTIWINDOW_VALIDATION_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_5val/scans_train}"
LOCK="$STATUS_ROOT/ptv3_multiwindow_token_panel_${TAG}.lock"
PANEL_STATUS="$STATUS_ROOT/ptv3_multiwindow_token_panel_${TAG}.json"
SMOKE_NAME="${PREFIX}_smoke"
SMOKE_RESULT="$RUNTIME/optimized_v3_trials/$SMOKE_NAME/result.json"

cd "$ROOT"
mkdir -p "$STATUS_ROOT"
if [[ -s "$PANEL_STATUS" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "complete")' "$PANEL_STATUS"; then
  echo "multiwindow_token_panel_already_complete"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "multiwindow_token_panel_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

"$PYTHON" - "$BATCH_STATUS" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d.get("phase", d.get("status")) == "passed"
print("multiwindow_geometry_batch_verified")
PY

env PTV3_TRAIN_RECON_ROOT="$TRAIN_ROOT" \
  PTV3_VALIDATION_RECON_ROOT="$VAL_ROOT" \
  PTV3_INTERFACE_PREFLIGHT_STATUS="$PREFLIGHT" \
  bash scripts/finalize_ptv3_corrected_reconstruction_interfaces_h800.sh

COVERAGE="$STATUS_ROOT/ptv3_input_target_coverage_multiwindow_${TAG}_5val.json"
"$PYTHON" scripts/audit_ptv3_input_target_coverage.py \
  --project-root "$ROOT" \
  --manifest "$RUNTIME/alignment_manifest_17train_5val_final.json" \
  --feature-root "$RUNTIME/data/extracted/embodied_scan_stage2_feat/HM3D" \
  --vle-root "$RUNTIME/data/extracted/embodied_scan_vle_data/ovon" \
  --reconstruction-root "$VAL_ROOT" --point-source reconstruction \
  --decisions-per-scene 64 --output "$COVERAGE"
"$PYTHON" - "$STATUS_ROOT/ptv3_input_target_coverage_corrected_5val.json" "$COVERAGE" <<'PY'
import json,sys
old,new=(json.load(open(path)) for path in sys.argv[1:])
old_obj=old["aggregate"]["target_objects"]["within_1m"]
old_front=old["aggregate"]["target_frontiers"]["within_1m"]
new_obj=new["aggregate"]["target_objects"]["within_1m"]
new_front=new["aggregate"]["target_frontiers"]["within_1m"]
assert new_obj >= old_obj + 0.10, (old_obj,new_obj)
assert new_front >= old_front + 0.10, (old_front,new_front)
print("multiwindow_target_coverage_gate_passed",old_obj,new_obj,old_front,new_front)
PY

# Re-run the frozen Sonata/PTv3 integrity gate on the expanded point clouds;
# passing the old 32K single-window gate is not sufficient evidence here.
env PTV3_SCENE_ROOT="$TRAIN_ROOT" PTV3_REPRESENTATION_GPU_INDEX=0 \
  PTV3_REPRESENTATION_SMOKE_STATUS="$STATUS_ROOT/ptv3_representation_multiwindow_${TAG}_smoke_3scene.json" \
  PTV3_REPRESENTATION_FORMAL_STATUS="$STATUS_ROOT/ptv3_representation_multiwindow_${TAG}_formal_17scene.json" \
  bash scripts/run_ptv3_representation_gate_h800.sh

common_env=(
  PTV3_TRAIN_RECON_ROOT="$TRAIN_ROOT"
  PTV3_VALIDATION_RECON_ROOT="$VAL_ROOT"
  PTV3_CORRECTED_INTERFACE_PREFLIGHT="$PREFLIGHT"
  PTV3_OPT_SMOKE_RESULT="$SMOKE_RESULT"
  PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=1
  PTV3_OPT_INITIAL_FUSION_SCALE=0.35
  PTV3_OPT_RAW_AUX_WEIGHT=1.0
  PTV3_OPT_ADAPTER_LR=3e-4
  PTV3_OPT_GATE_LR=1e-3
  PTV3_OPT_GROUND_BCE_WEIGHT=1.0
  PTV3_OPT_GROUND_LISTWISE_WEIGHT=0.25
  PTV3_OPT_DECISION_LOSS_WEIGHT=1.0
  PTV3_IDLE_CONFIRM_SECONDS=31
)

# The smoke itself is the only job allowed to skip the prior-smoke gate.
env "${common_env[@]}" \
  PTV3_OPT_TRIAL_NAME="$SMOKE_NAME" PTV3_OPT_GPU_INDEX=0 \
  PTV3_OPT_SKIP_SMOKE_GATE=1 PTV3_OPT_STEPS=2 PTV3_OPT_EVAL_EVERY=1 \
  PTV3_OPT_TRAIN_DECISIONS=2 PTV3_OPT_VALIDATION_DECISIONS=4 \
  PTV3_OPT_POINT_TOKEN_COUNT=256 \
  bash scripts/run_ptv3_optimized_v3_trial_h800.sh

trial_names=()
pids=()
gpu=0
for tokens in 64 128 256 512; do
  name="${PREFIX}_tok${tokens}"
  trial_names+=("$name")
  env "${common_env[@]}" \
    PTV3_OPT_TRIAL_NAME="$name" PTV3_OPT_GPU_INDEX="$gpu" \
    PTV3_OPT_STEPS=544 PTV3_OPT_EVAL_EVERY=136 \
    PTV3_OPT_TRAIN_DECISIONS=32 PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_POINT_TOKEN_COUNT="$tokens" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh &
  pids+=("$!")
  gpu=$((gpu + 1))
done
for pid in "${pids[@]}"; do wait "$pid"; done

# The no-point MTU3D branch must be bit-for-bit comparable with the established
# corrected single-window experiment. A point-cloud expansion is not allowed to
# silently redefine the navigation reference frame and thereby move baseline.
BASELINE_REFERENCE="${PTV3_BASELINE_REFERENCE_RESULT:-$RUNTIME/optimized_v3_trials/pointdep_v8_bce1_lw025_dec1/result.json}"
"$PYTHON" - "$BASELINE_REFERENCE" "$RUNTIME/optimized_v3_trials/${trial_names[0]}/result.json" <<'PY'
import json,sys
reference,current=(json.load(open(path)) for path in sys.argv[1:])
expected=reference["best_validation"]["aggregate"]["baseline"]
observed=current["best_validation"]["aggregate"]["baseline"]
keys=("mean_loss","ground_accuracy","ground_top5_accuracy","decision_accuracy","joint_accuracy","sample_count")
delta={key:observed[key]-expected[key] for key in keys if key != "sample_count"}
assert all(observed[key] == expected[key] for key in keys), (expected,observed,delta)
print("multiwindow_baseline_invariance_gate_passed",json.dumps(delta,sort_keys=True))
PY

selection_args=()
for name in "${trial_names[@]}"; do selection_args+=(--trial "$name"); done
SELECTED="$STATUS_ROOT/ptv3_multiwindow_selected_config_${TAG}.json"
"$PYTHON" scripts/select_ptv3_optimized_v3_config.py \
  "${selection_args[@]}" --output "$SELECTED"

"$PYTHON" - "$PANEL_STATUS" "$SELECTED" "$SMOKE_RESULT" "${trial_names[@]}" <<'PY'
import hashlib,json,sys
from pathlib import Path
status,selected,smoke,*names=map(Path,sys.argv[1:])
payload={
  "schema":"nav3r-ptv3-multiwindow-token-panel/v1",
  "status":"complete",
  "metric_scope":"offline_heldout_ovon_not_closed_loop_navigation",
  "smoke_result":str(smoke),
  "smoke_sha256":hashlib.sha256(smoke.read_bytes()).hexdigest(),
  "selected_config":str(selected),
  "selected_config_sha256":hashlib.sha256(selected.read_bytes()).hexdigest(),
  "trials":[str(name) for name in names],
  "closed_loop_navigation_claim_allowed":False,
  "sr_spl_claim_allowed":False,
}
status.write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY
echo "multiwindow_token_panel_complete"
