#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3G_SEED:-42}"
STEPS="${PHASE3G_STEPS:-500}"
VARIANT="${PHASE3G_VARIANT:-evalnorm_stage2_cov030}"
OUTPUT_STEM="${PHASE3G_OUTPUT_STEM:-phase3g_stage2}"
EVAL_ROOT="experiments/recon_phase3_20260721"
STAGE1="experiments/phase3_train_20260721/phase3_aligned_cov015_drift0_seed${SEED}_n500/model.safetensors"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"

if [[ ! -f "${STAGE1}" ]]; then
  echo "Missing passing stage-1 weights: ${STAGE1}" >&2
  exit 1
fi

export PHASE3_STEPS="${STEPS}"
export PHASE3_VARIANT="${VARIANT}"
export PHASE3_PRETRAINED="${STAGE1}"
export PHASE3_COVERAGE_WEIGHT="${PHASE3G_COVERAGE_WEIGHT:-0.30}"
export PHASE3_COVERAGE_SAMPLES=1024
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

echo "PHASE3G_STAGE2_COMPLETE selection_status=${selection_status}"
