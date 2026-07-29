#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STAGE1_STEPS="${PHASE3L_STAGE1_STEPS:-500}"
STAGE2_STEPS="${PHASE3L_STAGE2_STEPS:-250}"
STAGE1_VARIANT="curriculum_stage1_origin_cov015"
STAGE2_VARIANT="curriculum_stage2_eval_cov050_early250"
PHASE2_WEIGHTS="experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors"
EVAL_ROOT="experiments/recon_phase3_20260721"

for seed in 42 123 777; do
  export PHASE3_STEPS="${STAGE1_STEPS}"
  export PHASE3_VARIANT="${STAGE1_VARIANT}"
  export PHASE3_PRETRAINED="${PHASE2_WEIGHTS}"
  export PHASE3_COVERAGE_WEIGHT=0.15
  export PHASE3_COVERAGE_SAMPLES=1024
  export PHASE3_COVERAGE_NORMALIZATION=origin_scale
  export PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0
  bash scripts/run_phase3_optimization.sh train-long "${seed}"
  bash scripts/run_phase3_optimization.sh export "${seed}"

  stage1_weights="experiments/phase3_train_20260721/phase3_${STAGE1_VARIANT}_seed${seed}_n${STAGE1_STEPS}/model.safetensors"
  export PHASE3_STEPS="${STAGE2_STEPS}"
  export PHASE3_VARIANT="${STAGE2_VARIANT}"
  export PHASE3_PRETRAINED="${stage1_weights}"
  export PHASE3_COVERAGE_WEIGHT=0.50
  export PHASE3_COVERAGE_NORMALIZATION=evaluator
  bash scripts/run_phase3_optimization.sh train-long "${seed}"
  bash scripts/run_phase3_optimization.sh export "${seed}"
  bash scripts/run_phase3_optimization.sh eval-val "${seed}"
done

set +e
.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${EVAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
  --candidate "seed42=${EVAL_ROOT}/val_phase3_${STAGE2_VARIANT}_seed42_n${STAGE2_STEPS}/HM3D/metrics.json" \
  --candidate "seed123=${EVAL_ROOT}/val_phase3_${STAGE2_VARIANT}_seed123_n${STAGE2_STEPS}/HM3D/metrics.json" \
  --candidate "seed777=${EVAL_ROOT}/val_phase3_${STAGE2_VARIANT}_seed777_n${STAGE2_STEPS}/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --output "${EVAL_ROOT}/phase3l_curriculum_multiseed_selection.json"
selection_status=$?
set -e

echo "PHASE3L_CURRICULUM_MULTISEED_COMPLETE selection_status=${selection_status}"
