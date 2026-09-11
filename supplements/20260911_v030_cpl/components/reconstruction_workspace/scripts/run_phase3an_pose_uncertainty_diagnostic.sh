#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "${SCRIPT_DIR}")" == "immutable" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "${REPO_ROOT}"

POLICY="reports/phase3an_pose_uncertainty_local_confidence_policy.json"
CORE_MANIFEST="reports/provenance/phase3an_pose_uncertainty_diagnostic_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
PARENT="experiments/recon_phase3_20260721/phase3ai_phase3ah_seed42_trajectory_s0p1_noise20260721/HM3D/metrics.json"
OUTPUT_ROOT="experiments/recon_phase3_20260721/phase3an_pose_uncertainty_diagnostic_seed42_trajectory_s0p1_noise20260721"
CANDIDATE="${OUTPUT_ROOT}/HM3D/metrics.json"
REPORT="reports/phase3an_pose_uncertainty_diagnostic.json"
STATUS="experiments/recon_phase3_20260721/phase3an_pose_uncertainty_diagnostic.status"
LOCK="experiments/recon_phase3_20260721/phase3an_pose_uncertainty_diagnostic.lock"

[[ -f "${POLICY}" ]] || { echo "Missing policy: ${POLICY}" >&2; exit 1; }
[[ -f "${CORE_MANIFEST}" ]] || { echo "Missing core manifest: ${CORE_MANIFEST}" >&2; exit 1; }
[[ -f "${PARENT}" ]] || { echo "Missing paired parent metrics: ${PARENT}" >&2; exit 1; }
[[ -f "${WEIGHTS}" ]] || { echo "Missing parent weights: ${WEIGHTS}" >&2; exit 1; }
sha256sum -c "${CORE_MANIFEST}"

if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3an diagnostic is already claimed." >&2
  exit 1
fi
cleanup() {
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT

.venv/bin/python - "${POLICY}" "${WEIGHTS}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

policy_path = Path(sys.argv[1])
weights = Path(sys.argv[2])
policy = json.loads(policy_path.read_text(encoding="utf-8"))
if policy.get("status") != "predeclared_before_implementation_or_evaluation":
    raise SystemExit("Phase3an policy was not predeclared")
if policy.get("official_test_set_used") is not False:
    raise SystemExit("Phase3an policy touched the official test set")
expected = policy["parent"]["weights_sha256"]
actual = hashlib.sha256(weights.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Phase3an parent weights hash mismatch: {actual} != {expected}")
stage = policy["stage_a_no_training_diagnostic"]
if stage.get("training") != "none" or stage.get("noise_seed") != 20260721:
    raise SystemExit("Phase3an Stage A policy changed")
PY

mkdir -p "$(dirname "${STATUS}")"
printf 'evaluating fixed no-training diagnostic noise_seed=20260721 pid=%s\n' "$$" > "${STATUS}"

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
    --pose_residual_bank "${POSE_BANK}" \
    --pose_residual_sampling trajectory \
    --pose_residual_scale 0.1 \
    --pose_noise_probability 1.0 \
    --pose_noise_seed 20260721 \
    --pose_uncertainty_local_fusion \
    --pose_uncertainty_translation_reference 0.626469722201914 \
    --pose_uncertainty_rotation_reference_deg 16.9579819781286 \
    --pose_uncertainty_min_scale 0.2 \
    --weights "${WEIGHTS}" \
    --no_save_artifacts \
    --output_dir "${OUTPUT_ROOT}"
fi

set +e
.venv/bin/python scripts/summarize_phase3an_pose_uncertainty_diagnostic.py \
  --parent "${PARENT}" \
  --candidate "${CANDIDATE}" \
  --policy "${POLICY}" \
  --output "${REPORT}"
summary_status=$?
set -e

if [[ "${summary_status}" -eq 0 ]]; then
  final_state="complete_candidate_stage_b_allowed"
elif [[ "${summary_status}" -eq 2 ]]; then
  final_state="complete_no_candidate_stop"
else
  exit "${summary_status}"
fi
printf '%s\n' "${final_state}" > "${STATUS}"
exit 0
