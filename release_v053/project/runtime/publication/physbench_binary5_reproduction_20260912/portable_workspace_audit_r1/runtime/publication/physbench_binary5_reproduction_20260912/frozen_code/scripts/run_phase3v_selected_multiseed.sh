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

EVAL_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
SELECTION="reports/phase3_phase3v_stable_schedule_relanchor_cam030_seed42_n500_checkpoint_selection.json"
LOCK="${EVAL_ROOT}/phase3v_selected_multiseed.lock"
STATUS_FILE="${EVAL_ROOT}/phase3v_selected_multiseed.status"
VARIANT="phase3v_stable_schedule_relanchor_cam030"
STEPS=500
REPLICATION_SEEDS=(123 777)
FINAL_STATE="failed"

mkdir -p "${EVAL_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3v selected multiseed replication is already claimed." >&2
  exit 75
fi
cleanup() {
  code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${BASELINE}" "${SELECTION}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required artifact: ${required}" >&2
    exit 1
  fi
done

verify_sha256() {
  local expected="$1"
  local path="$2"
  local actual
  actual="$(sha256sum "${path}" | awk '{print $1}')"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "Phase3v provenance mismatch: ${path}" >&2
    echo "expected=${expected} actual=${actual}" >&2
    exit 1
  fi
}

# Replication must use the exact implementation that produced the seed-42
# checkpoint sweep.  These hashes are recorded in reports/phase3_protocol.json.
verify_sha256 \
  "6e2f8f70ee889689c9b7cd961448d3725cedb9eee8802c6270016727aa2384b1" \
  "nav3r/training_controls.py"
verify_sha256 \
  "50681d05b7fe605b7993d91f2f4611fb0b7585eecd1662bf71f539e14b8068bd" \
  "stream3r/models/multiview_dust3r_module.py"
verify_sha256 \
  "bfe806e595d3cb9d2117d1fb8322a8f7da17cc9877100a04b96b58a604062e1c" \
  "configs/experiment/nav3r/nav3r.yaml"
verify_sha256 \
  "bb5d69f97bbfd79bb415599c2f3a4cff16353959844e660c10e17e19ee8cc85e" \
  "scripts/run_phase3_optimization.sh"

selected_step="$(.venv/bin/python - "${SELECTION}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
selected = payload.get("selected")
if not isinstance(selected, str) or not selected.startswith("step"):
    raise SystemExit("Phase3v selection has no accepted step")
record = next(
    (item for item in payload.get("candidates", []) if item.get("name") == selected),
    None,
)
if record is None or not record.get("eligible"):
    raise SystemExit("Phase3v selected record is missing or ineligible")
print(int(selected.removeprefix("step")))
PY
)"
if (( selected_step < 1 || selected_step > STEPS )); then
  echo "Invalid selected Phase3v step: ${selected_step}" >&2
  exit 1
fi
REPORT="reports/phase3v_step${selected_step}_multiseed.json"
printf 'running pid=%s selected_step=%s seeds=42,123,777\n' \
  "$$" "${selected_step}" > "${STATUS_FILE}"

checkpoint_for_step() {
  local run_name="$1"
  local wanted_step="$2"
  local checkpoint_root="${TRAIN_ROOT}/${run_name}/checkpoints"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${checkpoint_root}" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -E "[-=]0*${wanted_step}\\.ckpt$" \
      | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected exactly one step-${wanted_step} checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

train_seed() {
  local seed="$1"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  if checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null 2>&1; then
    checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
    echo "Reuse completed ${run_name}; evaluate step ${selected_step}"
    return
  fi
  if [[ -d "${TRAIN_ROOT}/${run_name}" ]]; then
    echo "Partial run exists without a verified step-${STEPS} checkpoint: ${run_name}" >&2
    exit 1
  fi
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${STEPS}" \
  PHASE3_CHECKPOINT_INTERVAL="${selected_step}" \
  PHASE3_COVERAGE_WEIGHT=0.10 \
  PHASE3_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3_ANTI_FORGETTING_WEIGHT=500.0 \
  PHASE3_ANTI_FORGETTING_MODE=relative_rms \
  PHASE3_ANTI_FORGETTING_SCALE_FLOOR=1e-3 \
  PHASE3_LEARNING_RATE=5e-6 \
  PHASE3_CAMERA_LR_MULTIPLIER=0.30 \
  PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
  PHASE3_SCHEDULER_WARMUP_START_LR=5e-7 \
  PHASE3_SCHEDULER_ETA_MIN=5e-7 \
  PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=false \
  PHASE3_FREEZE_MODE=hint_camera_depth \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"
  checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null
  checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
}

export_and_evaluate() {
  local seed="$1"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  local checkpoint
  checkpoint="$(checkpoint_for_step "${run_name}" "${selected_step}")"
  local export_dir="${EXPORT_ROOT}/${run_name}_step${selected_step}"
  local weights="${export_dir}/model.safetensors"
  local output="${EVAL_ROOT}/val_${run_name}_step${selected_step}"
  mkdir -p "${export_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
  fi
  config="${TRAIN_ROOT}/${run_name}/.hydra/config.yaml"
  if [[ -f "${config}" ]]; then
    cp "${config}" "${export_dir}/training_config.yaml"
    sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
      > "${export_dir}/provenance.sha256"
  else
    sha256sum "${checkpoint}" "${weights}" > "${export_dir}/provenance.sha256"
  fi
  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt \
      --kf_every 1 \
      --max_views 8 \
      --prior_source mvsplat \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      --no-mvsplat_adaptive_depth \
      --weights "${weights}" \
      --output_dir "${output}" \
      --no_save_artifacts
  fi
}

for seed in "${REPLICATION_SEEDS[@]}"; do
  train_seed "${seed}"
  export_and_evaluate "${seed}"
done

seed42_metrics="${EVAL_ROOT}/val_phase3_${VARIANT}_seed42_n${STEPS}_step${selected_step}/HM3D/metrics.json"
for required in "${seed42_metrics}" \
  "${EVAL_ROOT}/val_phase3_${VARIANT}_seed123_n${STEPS}_step${selected_step}/HM3D/metrics.json" \
  "${EVAL_ROOT}/val_phase3_${VARIANT}_seed777_n${STEPS}_step${selected_step}/HM3D/metrics.json"; do
  [[ -f "${required}" ]] || { echo "Missing seed metrics: ${required}" >&2; exit 1; }
done

set +e
.venv/bin/python scripts/summarize_phase3_multiseed.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "${BASELINE}" \
  --require-metric-anchored \
  --required-seed 42 \
  --required-seed 123 \
  --required-seed 777 \
  --seed "42=${seed42_metrics}" \
  --seed "123=${EVAL_ROOT}/val_phase3_${VARIANT}_seed123_n${STEPS}_step${selected_step}/HM3D/metrics.json" \
  --seed "777=${EVAL_ROOT}/val_phase3_${VARIANT}_seed777_n${STEPS}_step${selected_step}/HM3D/metrics.json" \
  --output "${REPORT}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${summary_status}"
fi
printf '%s selected_step=%s summary_status=%s report=%s\n' \
  "${FINAL_STATE}" "${selected_step}" "${summary_status}" "${REPORT}" \
  > "${STATUS_FILE}"
echo "PHASE3V_SELECTED_MULTISEED_COMPLETE summary_status=${summary_status}"
exit "${summary_status}"
