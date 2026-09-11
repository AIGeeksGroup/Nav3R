#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STEPS="${1:?Usage: $0 SELECTED_STEPS}"
SEEDS=(42 123 777)
VARIANT="phase3r_hint_depth_multiseed"
EVAL_ROOT="experiments/recon_phase3_20260721"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
statuses=()

for seed in "${SEEDS[@]}"; do
  set +e
  PHASE3N_SEED="${seed}" \
  PHASE3N_STEPS="${STEPS}" \
  PHASE3N_CHECKPOINT_INTERVAL="${STEPS}" \
  PHASE3N_VARIANT="${VARIANT}" \
  PHASE3N_FREEZE_MODE=hint_depth \
  PHASE3N_REQUIRE_METRIC_ANCHORED=true \
  PHASE3N_COVERAGE_WEIGHT=0.10 \
  PHASE3N_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3N_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3N_ANTI_FORGETTING_WEIGHT=0.001 \
  PHASE3N_LEARNING_RATE=1e-5 \
    bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
  statuses+=("$?")
  set -e
done

summary_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "${BASELINE}"
  --require-metric-anchored
  --output "reports/phase3r_hint_depth_multiseed_n${STEPS}.json"
)
for seed in "${SEEDS[@]}"; do
  run="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  summary_args+=(
    --seed "${seed}=${EVAL_ROOT}/val_${run}_step${STEPS}/HM3D/metrics.json"
  )
done

set +e
.venv/bin/python scripts/summarize_phase3_multiseed.py "${summary_args[@]}"
summary_status=$?
set -e
printf 'individual_statuses=%s summary_status=%s\n' "${statuses[*]}" "${summary_status}"
exit "${summary_status}"
