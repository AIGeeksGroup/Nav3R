#!/usr/bin/env bash
set -euo pipefail

# Four-GPU screen for the candidate-conditioned high-resolution PTv3 stream.
# Only 64 tokens enter frozen MTU3D memory; a separate 512-4096 token stream is
# used by the trainable local residual.  Metrics are offline OVON only.
ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME="$ROOT/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-$RUNTIME/conda_env/bin/python}"
STATUS="$RUNTIME/status"
TRAIN_ROOT="${PTV3_MULTIWINDOW_TRAIN_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train}"
VAL_ROOT="${PTV3_MULTIWINDOW_VALIDATION_ROOT:-$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train}"
PREFLIGHT="${PTV3_INTERFACE_PREFLIGHT_STATUS:-$STATUS/ptv3_multiwindow_interface_preflight_canonicalref_stride4_v2.json}"
PRIOR_PANEL="${PTV3_PRIOR_PANEL_STATUS:-$STATUS/ptv3_multiwindow_token_panel_canonicalref_stride4_v2.json}"
PREFIX="${PTV3_CANDIDATE_LOCAL_PREFIX:-candidate_local_v1}"
LOCK="$STATUS/ptv3_candidate_local_panel.lock"
PANEL="$STATUS/ptv3_candidate_local_panel.json"
SMOKE_NAME="${PREFIX}_smoke"
SMOKE_RESULT="$RUNTIME/optimized_v3_trials/$SMOKE_NAME/result.json"

cd "$ROOT"
mkdir -p "$STATUS"
if [[ -s "$PANEL" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") not in ("complete","insufficient_gain"))' "$PANEL"; then
  echo "candidate_local_panel_already_complete"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "candidate_local_panel_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

"$PYTHON" - "$PRIOR_PANEL" "$PREFLIGHT" <<'PY'
import json,sys
panel,preflight=(json.load(open(path)) for path in sys.argv[1:])
assert panel["status"] == "complete"
assert preflight["status"] == "ready" and preflight["training_allowed"] is True
assert preflight["train_ready_count"] == 17
assert preflight["validation_ready_count"] == 5
print("candidate_local_prerequisites_verified")
PY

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
  PTV3_OPT_POINT_TOKEN_COUNT=64
  PTV3_IDLE_CONFIRM_SECONDS=31
)

env "${common_env[@]}" \
  PTV3_OPT_TRIAL_NAME="$SMOKE_NAME" PTV3_OPT_GPU_INDEX=0 \
  PTV3_OPT_SKIP_SMOKE_GATE=1 PTV3_OPT_STEPS=2 PTV3_OPT_EVAL_EVERY=1 \
  PTV3_OPT_TRAIN_DECISIONS=2 PTV3_OPT_VALIDATION_DECISIONS=4 \
  PTV3_OPT_SPATIAL_RESIDUAL_TOKEN_COUNT=1024 \
  bash scripts/run_ptv3_optimized_v3_trial_h800.sh

names=()
pids=()
gpu=0
for spatial_tokens in 512 1024 2048 4096; do
  name="${PREFIX}_res${spatial_tokens}"
  names+=("$name")
  env "${common_env[@]}" \
    PTV3_OPT_TRIAL_NAME="$name" PTV3_OPT_GPU_INDEX="$gpu" \
    PTV3_OPT_STEPS=544 PTV3_OPT_EVAL_EVERY=136 \
    PTV3_OPT_TRAIN_DECISIONS=32 PTV3_OPT_VALIDATION_DECISIONS=64 \
    PTV3_OPT_SPATIAL_RESIDUAL_TOKEN_COUNT="$spatial_tokens" \
    bash scripts/run_ptv3_optimized_v3_trial_h800.sh &
  pids+=("$!")
  gpu=$((gpu + 1))
done
for pid in "${pids[@]}"; do wait "$pid"; done

BASELINE_REFERENCE="$RUNTIME/optimized_v3_trials/pointdep_v8_bce1_lw025_dec1/result.json"
results=()
for name in "${names[@]}"; do
  results+=("$RUNTIME/optimized_v3_trials/$name/result.json")
done
"$PYTHON" - "$PANEL" "$BASELINE_REFERENCE" "${results[@]}" <<'PY'
import json,sys
from pathlib import Path

panel=Path(sys.argv[1])
reference=json.load(open(sys.argv[2]))
results=[json.load(open(path)) for path in sys.argv[3:]]
baseline=reference["best_validation"]["aggregate"]["baseline"]
keys=("mean_loss","ground_accuracy","ground_top5_accuracy","decision_accuracy","joint_accuracy","sample_count")
candidates=[]
for result in results:
    observed=result["best_validation"]["aggregate"]["baseline"]
    assert all(observed[key] == baseline[key] for key in keys), (baseline,observed)
    variants=[("learned",None,result["best_validation"]["aggregate"]["fused"])]
    variants.extend(
        ("fixed",float(scale),metrics["aggregate"]["fused"])
        for scale,metrics in result["fusion_scale_sweep"].items()
    )
    for source,scale,metrics in variants:
        candidates.append({
            "spatial_residual_token_count":result["spatial_residual_token_count"],
            "scale_source":source,
            "scale":scale,
            "metrics":metrics,
            "result":result["adapter"]["path"].rsplit("/",1)[0]+"/result.json",
        })
best=max(
    candidates,
    key=lambda item:(
        item["metrics"]["joint_accuracy"],
        -item["metrics"]["mean_loss"],
        item["metrics"]["ground_accuracy"],
    ),
)
delta={
    "mean_loss":best["metrics"]["mean_loss"]-baseline["mean_loss"],
    "ground_accuracy":best["metrics"]["ground_accuracy"]-baseline["ground_accuracy"],
    "decision_accuracy":best["metrics"]["decision_accuracy"]-baseline["decision_accuracy"],
    "joint_accuracy":best["metrics"]["joint_accuracy"]-baseline["joint_accuracy"],
}
gate=(delta["joint_accuracy"] >= 0.05 and delta["mean_loss"] <= -0.01)
payload={
    "schema":"nav3r-ptv3-candidate-local-panel/v1",
    "status":"complete" if gate else "insufficient_gain",
    "metric_scope":"offline_heldout_ovon_not_closed_loop_navigation",
    "baseline_invariance_gate_passed":True,
    "obvious_gain_gate":{
        "joint_accuracy_delta_min":0.05,
        "mean_loss_delta_max":-0.01,
        "passed":gate,
    },
    "baseline":baseline,
    "selected":best,
    "selected_minus_baseline":delta,
    "formal_multiseed_allowed":gate,
    "closed_loop_navigation_claim_allowed":False,
    "sr_spl_claim_allowed":False,
}
panel.write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY

echo "candidate_local_panel_complete"
