#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../.project-root" ]]; then
  cd "${SCRIPT_DIR}/.."
elif [[ -f "${SCRIPT_DIR}/../../.project-root" ]]; then
  cd "${SCRIPT_DIR}/../.."
else
  echo "Cannot locate Nav3R repository root from ${SCRIPT_DIR}" >&2
  exit 1
fi
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

LABEL="${1:?Usage: $0 LABEL CANDIDATE_WEIGHTS CANDIDATE_CLEAN_METRICS}"
CANDIDATE_WEIGHTS="${2:?Usage: $0 LABEL CANDIDATE_WEIGHTS CANDIDATE_CLEAN_METRICS}"
CANDIDATE_CLEAN_METRICS="${3:?Usage: $0 LABEL CANDIDATE_WEIGHTS CANDIDATE_CLEAN_METRICS}"
if [[ ! "${LABEL}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "LABEL may only contain letters, digits, dot, underscore, and dash." >&2
  exit 1
fi
EVAL_ROOT="experiments/recon_phase3_20260721"
BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
BASELINE_CLEAN="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
read -r -a SCALES <<< "${PHASE3T_SCALES:-0.1 0.25 1.0}"
read -r -a SEEDS <<< "${PHASE3T_SEEDS:-20260721 20260722 20260723}"
ACCEPTANCE_SCALE="${PHASE3T_ACCEPTANCE_SCALE:-0.1}"
RUN_LOCK="${EVAL_ROOT}/phase3t_empirical_pose_robustness.lock"
STATUS_FILE="${EVAL_ROOT}/phase3t_${LABEL}_empirical_pose_robustness.status"
REPORT="reports/phase3t_${LABEL}_empirical_pose_robustness.json"
FINAL_STATE="failed"

mkdir -p "${EVAL_ROOT}"
if ! mkdir "${RUN_LOCK}" 2>/dev/null; then
  echo "Phase3t empirical-pose robustness is already claimed." >&2
  exit 75
fi
cleanup() {
  code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${RUN_LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
printf 'running pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${CANDIDATE_WEIGHTS}" "${CANDIDATE_CLEAN_METRICS}" \
  "$(dirname "${CANDIDATE_CLEAN_METRICS}")/run_config.json" "${BASELINE_WEIGHTS}" \
  "${BASELINE_CLEAN}" "${POSE_BANK}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required artifact: ${required}" >&2
    exit 1
  fi
done

if ! printf '%s\n' "${SCALES[@]}" | awk -v target="${ACCEPTANCE_SCALE}" \
    'BEGIN { found=0 } { if (($1 + 0) == (target + 0)) found=1 } END { exit !found }'; then
  echo "Acceptance scale ${ACCEPTANCE_SCALE} is not included in PHASE3T_SCALES." >&2
  exit 1
fi

.venv/bin/python - "${CANDIDATE_WEIGHTS}" "${CANDIDATE_CLEAN_METRICS}" <<'PY'
import json
import sys
from pathlib import Path

weights = Path(sys.argv[1]).resolve()
metrics = Path(sys.argv[2])
config = json.loads(metrics.with_name("run_config.json").read_text(encoding="utf-8"))
recorded = config.get("weights")
if not recorded or Path(recorded).resolve() != weights:
    raise SystemExit(
        f"Candidate clean metrics do not belong to the supplied weights: {recorded!r} != {str(weights)!r}"
    )
PY

summary_args=(
  --baseline-clean "${BASELINE_CLEAN}"
  --candidate-clean "${CANDIDATE_CLEAN_METRICS}"
  --baseline-weights "${BASELINE_WEIGHTS}"
  --candidate-weights "${CANDIDATE_WEIGHTS}"
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --residual-bank "${POSE_BANK}"
  --acceptance-scale "${ACCEPTANCE_SCALE}"
  --output "${REPORT}"
)
for scale in "${SCALES[@]}"; do
  summary_args+=(--required-scale "${scale}")
done
for seed in "${SEEDS[@]}"; do
  summary_args+=(--required-seed "${seed}")
done

common=(
  --data_root data/processed_hm3d
  --split train
  --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no-mvsplat_adaptive_depth
  --pose_residual_bank "${POSE_BANK}"
  --pose_noise_probability 1.0
  --no_save_artifacts
)

for scale in "${SCALES[@]}"; do
  scale_tag="${scale//./p}"
  for seed in "${SEEDS[@]}"; do
    baseline_output="${EVAL_ROOT}/robust_phase1_empirical_s${scale_tag}_seed${seed}"
    candidate_output="${EVAL_ROOT}/robust_${LABEL}_empirical_s${scale_tag}_seed${seed}"
    baseline_metrics="${baseline_output}/HM3D/metrics.json"
    candidate_metrics="${candidate_output}/HM3D/metrics.json"
    if [[ ! -f "${baseline_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        --weights "${BASELINE_WEIGHTS}" \
        --output_dir "${baseline_output}" \
        --in_chans 5 \
        --hint_confidence_mode binary \
        --pose_residual_scale "${scale}" \
        --pose_noise_seed "${seed}"
    fi
    if [[ ! -f "${candidate_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        --weights "${CANDIDATE_WEIGHTS}" \
        --output_dir "${candidate_output}" \
        --in_chans 6 \
        --hint_confidence_mode mask_confidence \
        --local_hint_fusion \
        --local_hint_hidden_dim 64 \
        --pose_residual_scale "${scale}" \
        --pose_noise_seed "${seed}"
    fi
    summary_args+=(--pair "${scale}=${seed}=${baseline_metrics}=${candidate_metrics}")
  done
done

set +e
.venv/bin/python scripts/summarize_empirical_pose_robustness.py "${summary_args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${summary_status}"
fi
printf '%s summary_status=%s report=%s acceptance_scale=%s\n' \
  "${FINAL_STATE}" "${summary_status}" "${REPORT}" "${ACCEPTANCE_SCALE}" \
  > "${STATUS_FILE}"
exit "${summary_status}"
