#!/usr/bin/env bash
set -euo pipefail

# Isolate candidate-local PTv3 evidence from MTU3D's global visual memory.
# After one deterministic smoke, run at most four full-size jobs in parallel.
ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME="$ROOT/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-$RUNTIME/conda_env/bin/python}"
STATUS="$RUNTIME/status"
TRAIN_ROOT="$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_ROOT="$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"
PREFLIGHT="$STATUS/ptv3_multiwindow_interface_preflight_canonicalref_stride4_v2.json"
PRIOR_CAUSAL="$STATUS/ptv3_candidate_local_causal_panel.json"
PREFIX="candidate_local_residual_only_v1"
SMOKE_NAME="${PREFIX}_smoke"
SMOKE_RESULT="$RUNTIME/optimized_v3_trials/$SMOKE_NAME/result.json"
LOCK="$STATUS/ptv3_residual_only_causal_panel.lock"
OUTPUT="$STATUS/ptv3_residual_only_causal_panel.json"
PID_FILE="$STATUS/ptv3_residual_only_causal_panel.pid"

cd "$ROOT"
if [[ -s "$OUTPUT" ]]; then
  echo "residual_only_causal_panel_already_complete"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "residual_only_causal_panel_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
echo "$$" >"$PID_FILE"

"$PYTHON" - "$PRIOR_CAUSAL" <<'PY'
import json,sys
prior=json.load(open(sys.argv[1]))
assert prior["status"] == "complete"
assert prior["causal_point_signal_confirmed"] is False
print("residual_only_causal_prerequisites_verified")
PY

common_env=(
  PTV3_TRAIN_RECON_ROOT="$TRAIN_ROOT"
  PTV3_VALIDATION_RECON_ROOT="$VAL_ROOT"
  PTV3_CORRECTED_INTERFACE_PREFLIGHT="$PREFLIGHT"
  PTV3_OPT_SMOKE_RESULT="$SMOKE_RESULT"
  PTV3_OPT_ENABLE_SPATIAL_RESIDUAL=1
  PTV3_OPT_DISABLE_POINT_MEMORY_APPEND=1
  PTV3_OPT_INITIAL_FUSION_SCALE=0.35
  PTV3_OPT_RAW_AUX_WEIGHT=1.0
  PTV3_OPT_ADAPTER_LR=3e-4
  PTV3_OPT_GATE_LR=1e-3
  PTV3_OPT_GROUND_BCE_WEIGHT=1.0
  PTV3_OPT_GROUND_LISTWISE_WEIGHT=0.25
  PTV3_OPT_DECISION_LOSS_WEIGHT=1.0
  PTV3_OPT_POINT_TOKEN_COUNT=64
  PTV3_OPT_SPATIAL_RESIDUAL_TOKEN_COUNT=2048
  PTV3_IDLE_CONFIRM_SECONDS=31
)

env "${common_env[@]}" \
  PTV3_OPT_TRIAL_NAME="$SMOKE_NAME" PTV3_OPT_GPU_INDEX=0 \
  PTV3_OPT_SKIP_SMOKE_GATE=1 PTV3_OPT_STEPS=2 PTV3_OPT_EVAL_EVERY=1 \
  PTV3_OPT_TRAIN_DECISIONS=2 PTV3_OPT_VALIDATION_DECISIONS=4 \
  bash scripts/run_ptv3_optimized_v3_trial_h800.sh

names=()
pids=()
gpu=0
for ablation in full no_confidence shuffled_positions no_point_signal; do
  name="${PREFIX}_${ablation}"
  names+=("$name")
  env "${common_env[@]}" \
    PTV3_OPT_TRIAL_NAME="$name" PTV3_OPT_GPU_INDEX="$gpu" \
    PTV3_OPT_STEPS=544 PTV3_OPT_EVAL_EVERY=136 \
    PTV3_OPT_TRAIN_DECISIONS=32 PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_POINT_ABLATION="$ablation" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh &
  pids+=("$!")
  gpu=$((gpu + 1))
done
for pid in "${pids[@]}"; do wait "$pid"; done

results=()
for name in "${names[@]}"; do
  results+=("$RUNTIME/optimized_v3_trials/$name/result.json")
done
"$PYTHON" - "$OUTPUT" "${results[@]}" <<'PY'
import json,sys
from pathlib import Path

output=Path(sys.argv[1])
results=[json.load(open(path)) for path in sys.argv[2:]]
scale="0.5"
by_ablation={result["point_ablation"]:result for result in results}
baseline=by_ablation["full"]["best_validation"]["aggregate"]["baseline"]
metrics={
    name:result["fusion_scale_sweep"][scale]["aggregate"]["fused"]
    for name,result in by_ablation.items()
}
for result in results:
    assert result["point_memory_append_enabled"] is False
    assert result["best_validation"]["aggregate"]["baseline"] == baseline
gates={
    "full_beats_no_point_joint_by_2pp":(
        metrics["full"]["joint_accuracy"]
        - metrics["no_point_signal"]["joint_accuracy"] >= 0.02
    ),
    "full_beats_shuffled_joint_by_2pp":(
        metrics["full"]["joint_accuracy"]
        - metrics["shuffled_positions"]["joint_accuracy"] >= 0.02
    ),
    "full_improves_loss_by_0p01":(
        baseline["mean_loss"]-metrics["full"]["mean_loss"] >= 0.01
    ),
}
payload={
    "schema":"nav3r-ptv3-residual-only-causal-panel/v1",
    "status":(
        "causal_confirmed" if all(gates.values()) else "insufficient_causal_gain"
    ),
    "metric_scope":"offline_heldout_ovon_not_closed_loop_navigation",
    "fixed_fusion_scale":float(scale),
    "point_memory_append_enabled":False,
    "baseline":baseline,
    "metrics":metrics,
    "gates":gates,
    "closed_loop_navigation_claim_allowed":False,
    "sr_spl_claim_allowed":False,
}
output.write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY

echo "residual_only_causal_panel_complete"
