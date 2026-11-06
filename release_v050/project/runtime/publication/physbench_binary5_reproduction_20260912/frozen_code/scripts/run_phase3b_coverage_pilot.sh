#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3B_SEED:-42}"
STEPS="${PHASE3B_STEPS:-500}"
VARIANT="coverage_scale_v1"
COVERAGE_WEIGHT="${PHASE3B_COVERAGE_WEIGHT:-0.5}"
COVERAGE_SAMPLES="${PHASE3B_COVERAGE_SAMPLES:-1024}"
POSE_SCALE_DRIFT_WEIGHT="${PHASE3B_POSE_SCALE_DRIFT_WEIGHT:-1.0}"
EVAL_ROOT="experiments/recon_phase3_20260721"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"

export PHASE3_STEPS="${STEPS}"
export PHASE3_VARIANT="${VARIANT}"
export PHASE3_COVERAGE_WEIGHT="${COVERAGE_WEIGHT}"
export PHASE3_COVERAGE_SAMPLES="${COVERAGE_SAMPLES}"
export PHASE3_POSE_SCALE_DRIFT_WEIGHT="${POSE_SCALE_DRIFT_WEIGHT}"

bash scripts/run_phase3_optimization.sh train-long "${SEED}"
bash scripts/run_phase3_optimization.sh export "${SEED}"
bash scripts/run_phase3_optimization.sh eval-val "${SEED}"

.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
  --candidate "coverage_scale_seed${SEED}=${EVAL_ROOT}/val_${RUN_NAME}/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --output "${EVAL_ROOT}/phase3b_coverage_pilot_selection.json"

echo "PHASE3B_COVERAGE_PILOT_COMPLETE"
