#!/usr/bin/env bash
set -euo pipefail

# Phase-3r gets very close to the strict gate while freezing the camera and
# point heads. Refine only the evaluator-aligned coverage strength so that any
# change in completeness can be attributed to one controlled variable.

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED=42
STEPS=50
INTERVAL=25
EVAL_ROOT="experiments/recon_phase3_20260721"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
COVERAGE_WEIGHTS=(0.125 0.150)
statuses=()
RUN_LOCK="${EVAL_ROOT}/phase3s_coverage_refinement.lock"
if ! mkdir "${RUN_LOCK}" 2>/dev/null; then
  echo "Phase3s coverage refinement is already claimed." >&2
  exit 75
fi
trap 'rmdir "${RUN_LOCK}" 2>/dev/null || true' EXIT

for coverage in "${COVERAGE_WEIGHTS[@]}"; do
  tag="$(printf '%04d' "$(awk -v value="${coverage}" 'BEGIN { print value * 1000 }')")"
  variant="phase3s_cov${tag}"
  run_name="phase3_${variant}_seed${SEED}_n${STEPS}"
  train_root="logs/phase3_train/runs/${run_name}"
  skip_train=false
  if find "${train_root}/checkpoints" -maxdepth 1 -name '*.ckpt' -print -quit 2>/dev/null | grep -q .; then
    skip_train=true
  fi

  set +e
  PHASE3N_SEED="${SEED}" \
  PHASE3N_STEPS="${STEPS}" \
  PHASE3N_CHECKPOINT_INTERVAL="${INTERVAL}" \
  PHASE3N_VARIANT="${variant}" \
  PHASE3N_FREEZE_MODE=hint_depth \
  PHASE3N_REQUIRE_METRIC_ANCHORED=true \
  PHASE3N_SKIP_TRAIN="${skip_train}" \
  PHASE3N_COVERAGE_WEIGHT="${coverage}" \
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

selection_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "phase1_fixed=${BASELINE}"
  --raw-tolerance 0.005
  --raw-nc-tolerance 0.01
  --consistency-metric-tolerance 0.05
  --min-raw-improvement 0.02
  --require-metric-anchored
  --output reports/phase3s_coverage_refinement_seed42_n50_selection.json
)

for step in 25 50 75 100; do
  metrics="${EVAL_ROOT}/val_phase3_phase3r_hint_depth_seed42_n100_step${step}/HM3D/metrics.json"
  if [[ -f "${metrics}" ]]; then
    selection_args+=(--candidate "phase3r_step${step}=${metrics}")
  fi
done
for coverage in "${COVERAGE_WEIGHTS[@]}"; do
  tag="$(printf '%04d' "$(awk -v value="${coverage}" 'BEGIN { print value * 1000 }')")"
  for step in 25 50; do
    metrics="${EVAL_ROOT}/val_phase3_phase3s_cov${tag}_seed${SEED}_n${STEPS}_step${step}/HM3D/metrics.json"
    if [[ -f "${metrics}" ]]; then
      selection_args+=(--candidate "cov${tag}_step${step}=${metrics}")
    fi
  done
done

set +e
.venv/bin/python scripts/select_phase3_candidate.py "${selection_args[@]}"
selection_status=$?
set -e

printf 'individual_statuses=%s selection_status=%s\n' "${statuses[*]}" "${selection_status}"
exit "${selection_status}"
