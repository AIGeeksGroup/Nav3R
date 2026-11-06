#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "${SCRIPT_DIR}")" == "immutable" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "${REPO_ROOT}"
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

POLICY="reports/phase3ap_pose_uncertainty_mass_preserved_policy.json"
FAILURE_REPORT="reports/phase3an_pose_uncertainty_local_confidence_seed42.json"
CORE_MANIFEST="reports/provenance/phase3ap_pose_uncertainty_mass_preserved_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
PARENT="experiments/recon_phase3_20260721/phase3ai_phase3ah_seed42_trajectory_s0p1_noise20260721/HM3D/metrics.json"
OUTPUT_DIR="experiments/recon_phase3_20260721/phase3ap_pose_uncertainty_mass_preserved_seed42_trajectory_s0p1_noise20260721"
CANDIDATE="${OUTPUT_DIR}/HM3D/metrics.json"
REPORT="reports/phase3ap_pose_uncertainty_mass_preserved_diagnostic.json"
STATUS_FILE="experiments/recon_phase3_20260721/phase3ap_pose_uncertainty_mass_preserved_diagnostic.status"
LOCK="experiments/recon_phase3_20260721/phase3ap_pose_uncertainty_mass_preserved_diagnostic.lock"
FINAL_STATE=failed

if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ap diagnostic is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == failed ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${POLICY}" "${FAILURE_REPORT}" "${CORE_MANIFEST}" \
  "${SCENE_MANIFEST}" "${POSE_BANK}" "${WEIGHTS}" "${PARENT}"; do
  [[ -f "${required}" ]] || {
    echo "Missing Phase3ap prerequisite: ${required}" >&2
    exit 1
  }
done
sha256sum --check --strict "${CORE_MANIFEST}"

.venv/bin/python - "${POLICY}" "${FAILURE_REPORT}" "${WEIGHTS}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

policy = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
failure = Path(sys.argv[2])
weights = Path(sys.argv[3])
if (
    policy.get("status")
    != "predeclared_after_phase3an_failure_before_phase3ap_implementation_or_evaluation"
    or policy["implementation_constraints"].get("training") is not False
    or policy["implementation_constraints"].get("hyperparameter_sweep")
    is not False
    or policy.get("official_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3ap policy is incomplete or changed")
if (
    hashlib.sha256(failure.read_bytes()).hexdigest()
    != policy["parent_failure"]["report_sha256"]
):
    raise SystemExit("Phase3ap failure report hash mismatch")
if (
    hashlib.sha256(weights.read_bytes()).hexdigest()
    != policy["stage_a"]["weights_sha256"]
):
    raise SystemExit("Phase3ap weights hash mismatch")
PY

printf 'evaluating seed=42 noise_seed=20260721 no_training=true pid=%s\n' \
  "$$" > "${STATUS_FILE}"
if [[ ! -f "${CANDIDATE}" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    --data_root data/processed_hm3d \
    --split train \
    --scene_list_file "${SCENE_MANIFEST}" \
    --kf_every 1 \
    --max_views 8 \
    --prior_source mvsplat \
    --mvsplat_near 0.5 \
    --mvsplat_far 20.0 \
    --point_outlier_quantile 0.99 \
    --no-mvsplat_adaptive_depth \
    --geometry_camera_policy input_both \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64 \
    --pose_uncertainty_local_fusion \
    --pose_uncertainty_mass_preserving \
    --pose_uncertainty_translation_reference 0.626469722201914 \
    --pose_uncertainty_rotation_reference_deg 16.9579819781286 \
    --pose_uncertainty_min_scale 0.2 \
    --pose_residual_bank "${POSE_BANK}" \
    --pose_residual_sampling trajectory \
    --pose_residual_scale 0.1 \
    --pose_noise_probability 1.0 \
    --pose_noise_seed 20260721 \
    --weights "${WEIGHTS}" \
    --output_dir "${OUTPUT_DIR}" \
    --no_save_artifacts
fi

set +e
.venv/bin/python scripts/summarize_phase3ap_pose_uncertainty_mass_preserved.py \
  --parent "${PARENT}" \
  --candidate "${CANDIDATE}" \
  --policy "${POLICY}" \
  --failure-report "${FAILURE_REPORT}" \
  --output "${REPORT}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s report=%s\n' "${FINAL_STATE}" "${REPORT}" > "${STATUS_FILE}"
exit 0
