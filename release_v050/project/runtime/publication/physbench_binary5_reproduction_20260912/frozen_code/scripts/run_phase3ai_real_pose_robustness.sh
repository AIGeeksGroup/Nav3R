#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

COMPARISON_MODE="${PHASE3AI_COMPARISON_MODE:-local_refinement}"
if [[ "${COMPARISON_MODE}" == "local_refinement" ]]; then
  DEFAULT_SOURCE_REPORT="reports/phase3af_input_camera_local_confidence_multiseed.json"
  DEFAULT_LOGICAL_LABEL="phase3af_selected_seed42"
  DEFAULT_PARENT_LABEL="phase3ah_parent_seed42"
elif [[ "${COMPARISON_MODE}" == "global_candidate" ]]; then
  DEFAULT_SOURCE_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
  DEFAULT_LOGICAL_LABEL="phase3ah_seed42"
  DEFAULT_PARENT_LABEL="phase1_input_both"
else
  echo "Unsupported PHASE3AI_COMPARISON_MODE: ${COMPARISON_MODE}" >&2
  exit 1
fi
LOCAL_REPORT="${PHASE3AI_LOCAL_REPORT:-${DEFAULT_SOURCE_REPORT}}"
CORE_MANIFEST="reports/provenance/phase3ai_real_pose_robustness_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
RESIDUAL_SOURCE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
STATE_ROOT="experiments/recon_phase3_20260721"
REPORT="${PHASE3AI_REPORT:-reports/phase3ai_real_pose_robustness_seed42.json}"
STATUS_FILE="${PHASE3AI_STATUS_FILE:-${STATE_ROOT}/phase3ai_real_pose_robustness_seed42.status}"
LOGICAL_LABEL="${PHASE3AI_LOGICAL_LABEL:-${DEFAULT_LOGICAL_LABEL}}"
PARENT_LOGICAL_LABEL="${PHASE3AI_PARENT_LOGICAL_LABEL:-${DEFAULT_PARENT_LABEL}}"
LOCK="${STATE_ROOT}/phase3ai_real_pose_robustness.lock"
FINAL_STATE=failed
read -r -a SCALES <<< "${PHASE3AI_SCALES:-0.1 0.25 1.0}"
read -r -a NOISE_SEEDS <<< "${PHASE3AI_NOISE_SEEDS:-20260721 20260722 20260723}"
ACCEPTANCE_SCALE="${PHASE3AI_ACCEPTANCE_SCALE:-0.1}"
GLOBAL_ACTIVATION_REPORT="${PHASE3AI_GLOBAL_ACTIVATION_REPORT:-reports/phase3aj_patch_mean_local_confidence_seed42_selection.json}"
GLOBAL_POLICY="${PHASE3AI_GLOBAL_POLICY:-reports/phase3ak_phase3ah_real_pose_policy.json}"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ai real-pose robustness is already claimed." >&2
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

for required in "${LOCAL_REPORT}" "${CORE_MANIFEST}" "${SCENE_MANIFEST}" \
  "${POSE_BANK}" "${RESIDUAL_SOURCE_WEIGHTS}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3ai prerequisite: ${required}" >&2; exit 1; }
done
if [[ "${COMPARISON_MODE}" == "global_candidate" ]]; then
  for required in "${GLOBAL_ACTIVATION_REPORT}" "${GLOBAL_POLICY}"; do
    [[ -f "${required}" ]] || { echo "Missing global fallback prerequisite: ${required}" >&2; exit 1; }
  done
fi
sha256sum --check --strict "${CORE_MANIFEST}"

if [[ "${COMPARISON_MODE}" == "global_candidate" ]]; then
  .venv/bin/python - "${GLOBAL_ACTIVATION_REPORT}" "${GLOBAL_POLICY}" <<'PY'
import json
import sys
from pathlib import Path

selection = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
policy = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
if selection.get("status") != "complete":
    raise SystemExit("Phase3aj activation report is not complete")
if selection.get("official_test_set_used") is not False:
    raise SystemExit("Phase3aj activation report does not prove test isolation")
if selection.get("camera_policy") != "input_both":
    raise SystemExit("Phase3aj activation report uses the wrong camera policy")
candidates = selection.get("candidates") or []
if (
    int(selection.get("eligible_count", -1)) != 0
    or selection.get("selected") is not None
    or {item.get("name") for item in candidates}
    != {"step25", "step50", "step75", "step100"}
    or any(item.get("eligible") is not False for item in candidates)
):
    raise SystemExit("Phase3aj stop-loss activation condition has not been proven")
if (
    policy.get("status") != "predeclared_inactive"
    or (policy.get("selection_policy") or {}).get("no_checkpoint_search") is not True
    or (policy.get("selection_policy") or {}).get("no_hyperparameter_sweep") is not True
    or (policy.get("selection_policy") or {}).get("fixed_candidate")
    != "Phase3ah seed42 step400"
    or policy.get("official_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3ak fallback policy is incomplete or changed")
PY
fi

mapfile -t frozen < <(.venv/bin/python - "${LOCAL_REPORT}" "${COMPARISON_MODE}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
comparison_mode = sys.argv[2]
payload = json.loads(report_path.read_text(encoding="utf-8"))
if payload.get("all_seeds_eligible") is not True:
    raise SystemExit("Phase3ai requires an accepted source report")
if set(map(str, payload.get("required_seeds", []))) != {"42", "123", "777"}:
    raise SystemExit("Source report did not enforce all three training seeds")
if payload.get("official_test_set_used") is not False:
    raise SystemExit("Source report does not prove official-test isolation")
if payload.get("camera_policy") != "input_both":
    raise SystemExit("Phase3ai requires the production input_both camera policy")

def verify(record, path_key, hash_key):
    path = Path(record[path_key])
    if not path.is_file():
        raise SystemExit(f"Missing frozen artifact: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != record[hash_key]:
        raise SystemExit(f"Frozen artifact hash mismatch: {path}")
    return path

if comparison_mode == "local_refinement":
    parent = payload["parent_artifact_provenance"]["42"]
elif comparison_mode == "global_candidate":
    parent = payload["same_policy_phase1_provenance"]
else:
    raise SystemExit(f"Unsupported comparison mode: {comparison_mode}")
candidate = payload["seed_artifact_provenance"]["42"]
parent_metrics = verify(parent, "metrics_path", "metrics_sha256")
parent_weights = verify(parent, "weights_path", "weights_sha256")
candidate_metrics = verify(candidate, "metrics_path", "metrics_sha256")
candidate_weights = verify(candidate, "weights_path", "weights_sha256")
print("parent", parent_metrics, parent_weights, sep="\t")
print("candidate", candidate_metrics, candidate_weights, sep="\t")
PY
)
if [[ "${#frozen[@]}" -ne 2 ]]; then
  echo "Phase3ai expected exactly one frozen parent/candidate pair." >&2
  exit 1
fi
IFS=$'\t' read -r parent_tag PARENT_CLEAN PARENT_WEIGHTS <<< "${frozen[0]}"
IFS=$'\t' read -r candidate_tag CANDIDATE_CLEAN CANDIDATE_WEIGHTS <<< "${frozen[1]}"
[[ "${parent_tag}" == parent && "${candidate_tag}" == candidate ]] || exit 1

if ! printf '%s\n' "${SCALES[@]}" | awk -v target="${ACCEPTANCE_SCALE}" \
  'BEGIN { found=0 } { if (($1 + 0) == (target + 0)) found=1 } END { exit !found }'; then
  echo "Acceptance scale ${ACCEPTANCE_SCALE} is not included in PHASE3AI_SCALES." >&2
  exit 1
fi
if [[ "${#NOISE_SEEDS[@]}" -lt 3 ]]; then
  echo "Phase3ai requires at least three independent noise seeds." >&2
  exit 1
fi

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
  --pose_noise_probability 1.0
  --no_save_artifacts
)
candidate_model=(
  --in_chans 6
  --hint_confidence_mode mask_confidence
  --local_hint_fusion
  --local_hint_hidden_dim 64
)
if [[ "${COMPARISON_MODE}" == "local_refinement" ]]; then
  parent_model=("${candidate_model[@]}")
else
  parent_model=(
    --in_chans 5
    --hint_confidence_mode binary
    --no-local_hint_fusion
    --local_hint_hidden_dim 64
  )
fi
summary_args=(
  --parent-clean "${PARENT_CLEAN}"
  --candidate-clean "${CANDIDATE_CLEAN}"
  --parent-weights "${PARENT_WEIGHTS}"
  --candidate-weights "${CANDIDATE_WEIGHTS}"
  --residual-source-weights "${RESIDUAL_SOURCE_WEIGHTS}"
  --local-report "${LOCAL_REPORT}"
  --scene-manifest "${SCENE_MANIFEST}"
  --residual-bank "${POSE_BANK}"
  --acceptance-scale "${ACCEPTANCE_SCALE}"
  --comparison-mode "${COMPARISON_MODE}"
  --output "${REPORT}"
)
for scale in "${SCALES[@]}"; do
  summary_args+=(--required-scale "${scale}")
done
for seed in "${NOISE_SEEDS[@]}"; do
  summary_args+=(--required-seed "${seed}")
done

for scale in "${SCALES[@]}"; do
  scale_tag="${scale//./p}"
  for noise_seed in "${NOISE_SEEDS[@]}"; do
    printf 'evaluating scale=%s noise_seed=%s pid=%s\n' \
      "${scale}" "${noise_seed}" "$$" > "${STATUS_FILE}"
    parent_output="${STATE_ROOT}/phase3ai_${PARENT_LOGICAL_LABEL}_trajectory_s${scale_tag}_noise${noise_seed}"
    candidate_output="${STATE_ROOT}/phase3ai_${LOGICAL_LABEL}_trajectory_s${scale_tag}_noise${noise_seed}"
    parent_metrics="${parent_output}/HM3D/metrics.json"
    candidate_metrics="${candidate_output}/HM3D/metrics.json"
    if [[ ! -f "${parent_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        "${parent_model[@]}" \
        --weights "${PARENT_WEIGHTS}" \
        --pose_residual_scale "${scale}" \
        --pose_noise_seed "${noise_seed}" \
        --output_dir "${parent_output}"
    fi
    if [[ ! -f "${candidate_metrics}" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        "${candidate_model[@]}" \
        --weights "${CANDIDATE_WEIGHTS}" \
        --pose_residual_scale "${scale}" \
        --pose_noise_seed "${noise_seed}" \
        --output_dir "${candidate_output}"
    fi
    summary_args+=(--pair "${scale}=${noise_seed}=${parent_metrics}=${candidate_metrics}")
  done
done

set +e
.venv/bin/python scripts/summarize_phase3ai_real_pose_robustness.py "${summary_args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s report=%s acceptance_scale=%s\n' \
  "${FINAL_STATE}" "${REPORT}" "${ACCEPTANCE_SCALE}" > "${STATUS_FILE}"
exit "${summary_status}"
