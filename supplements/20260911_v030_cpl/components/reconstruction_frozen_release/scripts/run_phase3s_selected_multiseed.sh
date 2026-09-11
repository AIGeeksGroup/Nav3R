#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SELECTION_REPORT="${1:-reports/phase3s_coverage_refinement_seed42_n50_selection.json}"
read -r SELECTED COVERAGE_TAG STEPS < <(.venv/bin/python - "${SELECTION_REPORT}" <<'PY'
import json
import re
import sys

selected = json.load(open(sys.argv[1], encoding="utf-8")).get("selected")
if isinstance(selected, dict):
    selected = selected.get("name")
match = re.fullmatch(r"cov(\d{4})_step(\d+)", str(selected or ""))
if not match:
    raise SystemExit(f"Selection is not a Phase3s coverage candidate: {selected!r}")
print(selected, match.group(1), int(match.group(2)))
PY
)

COVERAGE_WEIGHT="$(awk -v tag="${COVERAGE_TAG}" 'BEGIN { printf "%.3f", (tag + 0) / 1000.0 }')"
SEEDS=(42 123 777)
VARIANT="phase3s_cov${COVERAGE_TAG}_multiseed"
EVAL_ROOT="experiments/recon_phase3_20260721"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
statuses=()
RUN_LOCK="${EVAL_ROOT}/phase3s_selected_multiseed.lock"
if ! mkdir "${RUN_LOCK}" 2>/dev/null; then
  echo "Phase3s selected multi-seed replication is already claimed." >&2
  exit 75
fi
trap 'rmdir "${RUN_LOCK}" 2>/dev/null || true' EXIT

for seed in "${SEEDS[@]}"; do
  run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  train_root="logs/phase3_train/runs/${run_name}"
  skip_train=false
  if find "${train_root}/checkpoints" -maxdepth 1 -name '*.ckpt' -print -quit 2>/dev/null | grep -q .; then
    skip_train=true
  fi
  set +e
  PHASE3N_SEED="${seed}" \
  PHASE3N_STEPS="${STEPS}" \
  PHASE3N_CHECKPOINT_INTERVAL="${STEPS}" \
  PHASE3N_VARIANT="${VARIANT}" \
  PHASE3N_FREEZE_MODE=hint_depth \
  PHASE3N_REQUIRE_METRIC_ANCHORED=true \
  PHASE3N_SKIP_TRAIN="${skip_train}" \
  PHASE3N_COVERAGE_WEIGHT="${COVERAGE_WEIGHT}" \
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

summary="reports/phase3s_cov${COVERAGE_TAG}_multiseed_n${STEPS}.json"
summary_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "${BASELINE}"
  --require-metric-anchored
  --output "${summary}"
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
printf 'selected=%s coverage=%s steps=%s individual_statuses=%s summary_status=%s\n' \
  "${SELECTED}" "${COVERAGE_WEIGHT}" "${STEPS}" "${statuses[*]}" "${summary_status}"
exit "${summary_status}"
