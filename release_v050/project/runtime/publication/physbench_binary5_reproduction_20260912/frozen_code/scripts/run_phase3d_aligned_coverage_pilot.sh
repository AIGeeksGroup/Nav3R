#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3D_SEED:-42}"
STEPS="${PHASE3D_STEPS:-500}"
VARIANT="${PHASE3D_VARIANT:-aligned_cov010_drift0}"
OUTPUT_STEM="${PHASE3D_OUTPUT_STEM:-phase3d_aligned_coverage}"
EVAL_ROOT="experiments/recon_phase3_20260721"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"

export PHASE3_STEPS="${STEPS}"
export PHASE3_VARIANT="${VARIANT}"
export PHASE3_COVERAGE_WEIGHT="${PHASE3D_COVERAGE_WEIGHT:-0.1}"
export PHASE3_COVERAGE_SAMPLES="${PHASE3D_COVERAGE_SAMPLES:-1024}"
export PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0

bash scripts/run_phase3_optimization.sh train-long "${SEED}"
bash scripts/run_phase3_optimization.sh export "${SEED}"
bash scripts/run_phase3_optimization.sh eval-val "${SEED}"

set +e
.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
  --candidate "${VARIANT}=${EVAL_ROOT}/val_${RUN_NAME}/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --output "${EVAL_ROOT}/${OUTPUT_STEM}_selection.json"
selection_status=$?
set -e

echo "PHASE3D_ALIGNED_COVERAGE_COMPLETE selection_status=${selection_status}"
