#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STEPS="${PHASE3_STEPS:-1000}"
SEEDS=(42 123 777)
EVAL_ROOT="experiments/recon_phase3_20260721"
VAL_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"

if [[ ! -f "${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" ]]; then
  bash scripts/run_phase3_optimization.sh eval-baseline-artifacts
fi

for seed in "${SEEDS[@]}"; do
  PHASE3_STEPS="${STEPS}" bash scripts/run_phase3_optimization.sh train-long "${seed}"
  PHASE3_STEPS="${STEPS}" bash scripts/run_phase3_optimization.sh export "${seed}"
  PHASE3_STEPS="${STEPS}" bash scripts/run_phase3_optimization.sh eval-val "${seed}"
done

selection_args=(
  --scene-manifest "${VAL_MANIFEST}"
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json"
  --raw-tolerance 0.005
  --output "${EVAL_ROOT}/phase3_selection.json"
)
for seed in "${SEEDS[@]}"; do
  run="phase3_local_consistency_empirical_seed${seed}_n${STEPS}"
  selection_args+=(
    --candidate "seed${seed}=${EVAL_ROOT}/val_${run}/HM3D/metrics.json"
  )
done
.venv/bin/python scripts/select_phase3_candidate.py "${selection_args[@]}"

echo "PHASE3_MULTISEED_COMPLETE"
