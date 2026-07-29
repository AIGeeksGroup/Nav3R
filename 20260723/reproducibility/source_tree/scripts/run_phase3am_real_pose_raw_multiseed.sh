#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
PHASE3AK_REPORT="reports/phase3ak_phase3ah_real_pose_acceptance_scale_rejection.json"
PHASE3AL_REPORT="reports/phase3al_trajectory_local_confidence_seed42.json"
POLICY="reports/phase3am_real_pose_raw_multiseed_policy.json"
CORE_MANIFEST="reports/provenance/phase3am_real_pose_raw_multiseed_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
STATE_ROOT="experiments/recon_phase3_20260721"
OUTPUT_REPORT="reports/phase3am_real_pose_raw_multiseed.json"
STATUS_FILE="${STATE_ROOT}/phase3am_real_pose_raw_multiseed.status"
LOCK="${STATE_ROOT}/phase3am_real_pose_raw_multiseed.lock"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3am is already claimed." >&2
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

for required in "${GLOBAL_REPORT}" "${PHASE3AK_REPORT}" "${PHASE3AL_REPORT}" \
  "${POLICY}" "${CORE_MANIFEST}" "${SCENE_MANIFEST}" "${POSE_BANK}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3am prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

mapfile -t frozen < <(
  .venv/bin/python - "${GLOBAL_REPORT}" "${PHASE3AK_REPORT}" \
    "${PHASE3AL_REPORT}" "${POLICY}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

global_report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
phase3ak = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
phase3al = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
policy = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
if (
    global_report.get("all_seeds_eligible") is not True
    or set(map(int, global_report.get("required_seeds", []))) != {42, 123, 777}
    or global_report.get("camera_policy") != "input_both"
    or global_report.get("official_test_set_used") is not False
):
    raise SystemExit("Phase3am requires accepted Phase3ah three-seed evidence")
if (
    phase3ak.get("accepted") is not False
    or phase3ak.get("acceptance", {}).get("material_raw_gain") is not True
    or phase3ak.get("acceptance", {}).get("reliability_gate") is not False
):
    raise SystemExit("Phase3am requires the Phase3ak Raw/reliability diagnosis")
if (
    phase3al.get("accepted") is not False
    or phase3al.get("early_stopped") is not True
    or phase3al.get("training_completed") is not True
):
    raise SystemExit("Phase3am requires the Phase3al structural rejection")
if (
    policy.get("status") != "predeclared_before_evaluation"
    or policy.get("selection_policy", {}).get("no_training") is not True
    or policy.get("selection_policy", {}).get("no_checkpoint_search") is not True
    or policy.get("selection_policy", {}).get("no_hyperparameter_sweep") is not True
    or policy.get("selection_policy", {}).get("no_pose_scale_sweep") is not True
    or policy.get("official_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3am policy is incomplete or changed")

def verify(record, path_key, hash_key):
    path = Path(record[path_key])
    if not path.is_file():
        raise SystemExit(f"Missing frozen artifact: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record[hash_key]:
        raise SystemExit(f"Frozen artifact hash mismatch: {path}")
    return path

parent = global_report["same_policy_phase1_provenance"]
print("parent", verify(parent, "weights_path", "weights_sha256"), sep="\t")
for seed in (42, 123, 777):
    record = global_report["seed_artifact_provenance"][str(seed)]
    print(seed, verify(record, "weights_path", "weights_sha256"), sep="\t")
PY
)
if [[ "${#frozen[@]}" -ne 4 ]]; then
  echo "Phase3am expected one parent and three candidate artifact rows." >&2
  exit 1
fi
IFS=$'\t' read -r parent_tag PARENT_WEIGHTS <<< "${frozen[0]}"
[[ "${parent_tag}" == parent ]] || exit 1
declare -A CANDIDATE_WEIGHTS
for row in "${frozen[@]:1}"; do
  IFS=$'\t' read -r seed weights <<< "${row}"
  CANDIDATE_WEIGHTS[${seed}]="${weights}"
done

common=(
  --data_root data/processed_hm3d
  --split train
  --scene_list_file "${SCENE_MANIFEST}"
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no-mvsplat_adaptive_depth
  --geometry_camera_policy input_both
  --pose_residual_bank "${POSE_BANK}"
  --pose_residual_sampling trajectory
  --pose_residual_scale 0.1
  --pose_noise_probability 1.0
  --in_chans 6
  --hint_confidence_mode mask_confidence
  --local_hint_fusion
  --local_hint_hidden_dim 64
  --no_save_artifacts
)

for training_seed in 123 777; do
  for noise_seed in 20260721 20260722 20260723; do
    output="${STATE_ROOT}/phase3am_phase3ah_seed${training_seed}_trajectory_s0p1_noise${noise_seed}"
    metrics="${output}/HM3D/metrics.json"
    printf 'evaluating training_seed=%s noise_seed=%s pid=%s\n' \
      "${training_seed}" "${noise_seed}" "$$" > "${STATUS_FILE}"
    if [[ ! -f "${metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        --weights "${CANDIDATE_WEIGHTS[${training_seed}]}" \
        --pose_noise_seed "${noise_seed}" \
        --output_dir "${output}"
    fi
  done
done

summary_args=(
  --global-report "${GLOBAL_REPORT}"
  --phase3ak-report "${PHASE3AK_REPORT}"
  --phase3al-report "${PHASE3AL_REPORT}"
  --policy "${POLICY}"
  --scene-manifest "${SCENE_MANIFEST}"
  --output "${OUTPUT_REPORT}"
)
for training_seed in 42 123 777; do
  for noise_seed in 20260721 20260722 20260723; do
    parent_metrics="${STATE_ROOT}/phase3ai_phase1_input_both_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
    if [[ "${training_seed}" -eq 42 ]]; then
      candidate_metrics="${STATE_ROOT}/phase3ai_phase3ah_seed42_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
    else
      candidate_metrics="${STATE_ROOT}/phase3am_phase3ah_seed${training_seed}_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
    fi
    [[ -f "${parent_metrics}" ]] || { echo "Missing Phase3am parent metrics: ${parent_metrics}" >&2; exit 1; }
    [[ -f "${candidate_metrics}" ]] || { echo "Missing Phase3am candidate metrics: ${candidate_metrics}" >&2; exit 1; }
    summary_args+=(
      --record "${training_seed}=${noise_seed}=${parent_metrics}=${candidate_metrics}"
    )
  done
done

set +e
.venv/bin/python scripts/summarize_phase3am_real_pose_raw_multiseed.py \
  "${summary_args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s report=%s\n' "${FINAL_STATE}" "${OUTPUT_REPORT}" > "${STATUS_FILE}"
exit "${summary_status}"
