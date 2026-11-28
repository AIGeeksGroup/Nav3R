#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STEPS="${PHASE3F_STEPS:-1000}"
COVERAGE_WEIGHT="${PHASE3F_COVERAGE_WEIGHT:-0.15}"
VARIANT="aligned_cov015_drift0"
EVAL_ROOT="experiments/recon_phase3_20260721"

export PHASE3_STEPS="${STEPS}"
export PHASE3_VARIANT="${VARIANT}"
export PHASE3_COVERAGE_WEIGHT="${COVERAGE_WEIGHT}"
export PHASE3_COVERAGE_SAMPLES=1024
export PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0

for seed in 42 123 777; do
  bash scripts/run_phase3_optimization.sh train-long "${seed}"
  bash scripts/run_phase3_optimization.sh export "${seed}"
  bash scripts/run_phase3_optimization.sh eval-val "${seed}"
done

set +e
.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
  --candidate "seed42=${EVAL_ROOT}/val_phase3_${VARIANT}_seed42_n${STEPS}/HM3D/metrics.json" \
  --candidate "seed123=${EVAL_ROOT}/val_phase3_${VARIANT}_seed123_n${STEPS}/HM3D/metrics.json" \
  --candidate "seed777=${EVAL_ROOT}/val_phase3_${VARIANT}_seed777_n${STEPS}/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --output "${EVAL_ROOT}/phase3f_aligned_multiseed_selection.json"
selection_status=$?
set -e

echo "PHASE3F_ALIGNED_MULTISEED_COMPLETE selection_status=${selection_status}"
