#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3C_SEED:-42}"
STEPS="${PHASE3C_STEPS:-500}"
EVAL_ROOT="experiments/recon_phase3_20260721"

run_variant() {
  local variant="$1"
  local coverage_weight="$2"
  local drift_weight="$3"
  export PHASE3_STEPS="${STEPS}"
  export PHASE3_VARIANT="${variant}"
  export PHASE3_COVERAGE_WEIGHT="${coverage_weight}"
  export PHASE3_COVERAGE_SAMPLES=1024
  export PHASE3_POSE_SCALE_DRIFT_WEIGHT="${drift_weight}"
  bash scripts/run_phase3_optimization.sh train-long "${SEED}"
  bash scripts/run_phase3_optimization.sh export "${SEED}"
  bash scripts/run_phase3_optimization.sh eval-val "${SEED}"
}

# Factor the failed phase-3b pilot into interpretable low-weight terms before
# committing GPU time to another three-seed, 1000-step run.
run_variant "ablate_cov025_drift0" 0.25 0.0
run_variant "ablate_cov0_drift025" 0.0 0.25
run_variant "ablate_cov025_drift025" 0.25 0.25

set +e
.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
  --candidate "cov025_drift0=${EVAL_ROOT}/val_phase3_ablate_cov025_drift0_seed${SEED}_n${STEPS}/HM3D/metrics.json" \
  --candidate "cov0_drift025=${EVAL_ROOT}/val_phase3_ablate_cov0_drift025_seed${SEED}_n${STEPS}/HM3D/metrics.json" \
  --candidate "cov025_drift025=${EVAL_ROOT}/val_phase3_ablate_cov025_drift025_seed${SEED}_n${STEPS}/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --output "${EVAL_ROOT}/phase3c_loss_ablation_selection.json"
selection_status=$?
set -e

echo "PHASE3C_LOSS_ABLATION_COMPLETE selection_status=${selection_status}"
