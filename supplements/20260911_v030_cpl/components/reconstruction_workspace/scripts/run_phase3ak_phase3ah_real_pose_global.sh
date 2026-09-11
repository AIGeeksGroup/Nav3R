#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

IMMUTABLE="scripts/immutable/run_phase3ai_real_pose_robustness_c6e9bb15.sh"
EXPECTED_IMMUTABLE_SHA256="65f77e6df1530426b029e3961d823282892df60ca8ff84a71a6e428a282fb5cf"
ACTUAL_IMMUTABLE_SHA256="$(sha256sum "${IMMUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL_IMMUTABLE_SHA256}" != "${EXPECTED_IMMUTABLE_SHA256}" ]]; then
  echo "Phase3ak Phase3ai wrapper hash mismatch" >&2
  exit 1
fi

export PHASE3AI_COMPARISON_MODE="global_candidate"
export PHASE3AI_LOCAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
export PHASE3AI_GLOBAL_ACTIVATION_REPORT="reports/phase3aj_patch_mean_local_confidence_seed42_selection.json"
export PHASE3AI_GLOBAL_POLICY="reports/phase3ak_phase3ah_real_pose_policy.json"
export PHASE3AI_REPORT="reports/phase3ak_phase3ah_real_pose_robustness_seed42.json"
export PHASE3AI_STATUS_FILE="experiments/recon_phase3_20260721/phase3ak_phase3ah_real_pose_robustness_seed42.status"
export PHASE3AI_LOGICAL_LABEL="phase3ah_seed42"
export PHASE3AI_PARENT_LOGICAL_LABEL="phase1_input_both"
export PHASE3AI_SCALES="0.1 0.25 1.0"
export PHASE3AI_NOISE_SEEDS="20260721 20260722 20260723"
export PHASE3AI_ACCEPTANCE_SCALE="0.1"

exec bash "${IMMUTABLE}"
