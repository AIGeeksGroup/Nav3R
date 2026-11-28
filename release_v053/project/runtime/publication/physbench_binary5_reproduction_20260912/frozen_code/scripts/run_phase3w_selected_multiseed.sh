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

GLOBAL_MULTISEED_REPORT="${PHASE3W_GLOBAL_MULTISEED_REPORT:?Set the accepted Phase3v multi-seed report}"
SEED42_SELECTION="${PHASE3W_SEED42_SELECTION:-reports/phase3_phase3w_local_gate_calibrated_seed42_n100_local_confidence_selection.json}"
CORE_HASH_MANIFEST="${PHASE3W_CORE_HASH_MANIFEST:?Set the frozen Phase3w core SHA256 manifest}"
GLOBAL_BASELINE="${PHASE3W_GLOBAL_BASELINE:-experiments/recon_phase3_20260721/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json}"
VARIANT="${PHASE3W_VARIANT:-phase3w_local_gate_calibrated}"
STEPS="${PHASE3W_STEPS:-100}"
CHECKPOINT_INTERVAL="${PHASE3W_CHECKPOINT_INTERVAL:-25}"
LEARNING_RATE="${PHASE3W_LEARNING_RATE:-1e-4}"
CALIBRATION_WEIGHT="${PHASE3W_CALIBRATION_WEIGHT:-0.05}"
RELIABILITY_SCALE="${PHASE3W_RELIABILITY_SCALE:-0.10}"
STATE_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
REPORT="reports/phase3w_local_confidence_multiseed.json"
LOCK="${STATE_ROOT}/phase3w_local_confidence_multiseed.lock"
STATUS_FILE="${STATE_ROOT}/phase3w_local_confidence_multiseed.status"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3w local-confidence multi-seed replication is already claimed." >&2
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

for required in "${GLOBAL_MULTISEED_REPORT}" "${SEED42_SELECTION}" \
  "${CORE_HASH_MANIFEST}" "${GLOBAL_BASELINE}"; do
  [[ -f "${required}" ]] || { echo "Missing required artifact: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_HASH_MANIFEST}"

selected_step="$(.venv/bin/python - "${SEED42_SELECTION}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
selected = payload.get("selected")
if not isinstance(selected, str) or not selected.startswith("step"):
    raise SystemExit("Seed-42 local-confidence selection has no accepted step")
record = next(
    (item for item in payload.get("candidates", []) if item.get("name") == selected),
    None,
)
if record is None or not record.get("eligible"):
    raise SystemExit("Seed-42 selected local-confidence record is ineligible")
print(int(selected.removeprefix("step")))
PY
)"
if (( selected_step < 1 || selected_step > STEPS )); then
  echo "Invalid local-confidence selected step: ${selected_step}" >&2
  exit 1
fi
if (( selected_step % CHECKPOINT_INTERVAL != 0 )); then
  echo "Selected local-confidence step is outside the frozen checkpoint grid: ${selected_step}" >&2
  exit 1
fi
if (( STEPS % CHECKPOINT_INTERVAL != 0 )); then
  echo "The full Phase3w horizon must lie on the frozen checkpoint grid." >&2
  exit 1
fi

mapfile -t parent_specs < <(.venv/bin/python - "${GLOBAL_MULTISEED_REPORT}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
required = {"42", "123", "777"}
if payload.get("all_seeds_eligible") is not True:
    raise SystemExit("Global multi-seed report is not accepted")
if set(map(str, payload.get("required_seeds", []))) != required:
    raise SystemExit("Global multi-seed report does not enforce seeds 42/123/777")
metrics = payload.get("seed_metric_paths", {})
provenance = payload.get("seed_artifact_provenance", {})
for seed in sorted(required, key=int):
    record = provenance.get(seed) or {}
    if not metrics.get(seed) or not record.get("weights_path"):
        raise SystemExit(f"Global multi-seed report lacks seed {seed} provenance")
    print(seed, metrics[seed], record["weights_path"], sep="\t")
PY
)
if [[ "${#parent_specs[@]}" -ne 3 ]]; then
  echo "Expected exactly three global parent specifications." >&2
  exit 1
fi
printf 'running pid=%s selected_step=%s seeds=42,123,777\n' \
  "$$" "${selected_step}" > "${STATUS_FILE}"

checkpoint_for_step() {
  local run_name="$1"
  local wanted_step="$2"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${TRAIN_ROOT}/${run_name}/checkpoints" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -E "[-=]0*${wanted_step}\\.ckpt$" \
      | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected one step-${wanted_step} checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

verify_training_config() {
  local run_name="$1"
  local seed="$2"
  local parent_weights="$3"
  .venv/bin/python - \
    "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" \
    "${seed}" "${STEPS}" "${parent_weights}" \
    "${LEARNING_RATE}" "${CALIBRATION_WEIGHT}" "${RELIABILITY_SCALE}" <<'PY'
import sys
from pathlib import Path

import yaml

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Missing training config: {path}")
config = yaml.safe_load(path.read_text(encoding="utf-8"))
seed, steps = int(sys.argv[2]), int(sys.argv[3])
parent = Path(sys.argv[4]).resolve()
learning_rate, calibration, reliability = map(float, sys.argv[5:8])
model = config["model"]
checks = {
    "seed": (int(config["seed"]), seed),
    # run_phase3_optimization.sh expresses the finite one-epoch horizon through
    # limit_train_batches; max_steps remains Lightning's default (-1).
    "trainer.limit_train_batches": (
        int(config["trainer"]["limit_train_batches"]), steps
    ),
    "trainer.max_epochs": (int(config["trainer"]["max_epochs"]), 1),
    "model.net.freeze": (model["net"]["freeze"], "local_hint_gate"),
    "model.scheduler_preserve_group_ratios": (
        bool(model["scheduler_preserve_group_ratios"]), True
    ),
    "model.optimizer.lr": (float(model["optimizer"]["lr"]), learning_rate),
    "model.nav3r_local_gate_calibration_weight": (
        float(model["nav3r_local_gate_calibration_weight"]), calibration
    ),
    "model.nav3r_local_gate_reliability_scale": (
        float(model["nav3r_local_gate_reliability_scale"]), reliability
    ),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(f"Training config mismatch {name}: {actual!r} != {expected!r}")
if Path(model["pretrained"]).resolve() != parent:
    raise SystemExit(
        f"Training parent mismatch: {Path(model['pretrained']).resolve()} != {parent}"
    )
PY
}

evaluate_parent_reliability() {
  local seed="$1"
  local authoritative_metrics="$2"
  local parent_weights="$3"
  local output="${STATE_ROOT}/val_${VARIANT}_multiseed_parent_seed${seed}_reliability"
  local refreshed="${output}/HM3D/metrics.json"
  if [[ ! -f "${refreshed}" ]]; then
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
      --weights "${parent_weights}" \
      --output_dir "${output}" \
      --no_save_artifacts
  fi
  .venv/bin/python scripts/verify_metrics_refresh.py \
    --authoritative "${authoritative_metrics}" \
    --refreshed "${refreshed}" \
    --weights "${parent_weights}"
  printf '%s\n' "${refreshed}"
}

train_local_seed() {
  local seed="$1"
  local parent_weights="$2"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  if checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null 2>&1; then
    checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
    verify_training_config "${run_name}" "${seed}" "${parent_weights}"
    return
  fi
  if [[ -d "${TRAIN_ROOT}/${run_name}" ]]; then
    echo "Partial local-confidence run exists: ${run_name}" >&2
    exit 1
  fi
  PHASE3_PRETRAINED="${parent_weights}" \
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${STEPS}" \
  PHASE3_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}" \
  PHASE3_COVERAGE_WEIGHT=0.10 \
  PHASE3_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3_ANTI_FORGETTING_WEIGHT=0.0 \
  PHASE3_ANTI_FORGETTING_MODE=relative_rms \
  PHASE3_LEARNING_RATE="${LEARNING_RATE}" \
  PHASE3_CAMERA_LR_MULTIPLIER=1.0 \
  PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
  PHASE3_SCHEDULER_WARMUP_START_LR=1e-5 \
  PHASE3_SCHEDULER_ETA_MIN=1e-5 \
  PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
  PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT="${CALIBRATION_WEIGHT}" \
  PHASE3_LOCAL_GATE_RELIABILITY_SCALE="${RELIABILITY_SCALE}" \
  PHASE3_FREEZE_MODE=local_hint_gate \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"
  checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null
  checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
  verify_training_config "${run_name}" "${seed}" "${parent_weights}"
}

export_and_evaluate() {
  local seed="$1"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  local checkpoint
  checkpoint="$(checkpoint_for_step "${run_name}" "${selected_step}")"
  local export_dir="${EXPORT_ROOT}/${run_name}_step${selected_step}"
  local weights="${export_dir}/model.safetensors"
  local output="${STATE_ROOT}/val_${run_name}_step${selected_step}"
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
  if [[ -f "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" ]]; then
    cp "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" "${export_dir}/training_config.yaml"
  fi
  sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
    > "${export_dir}/provenance.sha256"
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
  printf '%s\t%s\n' "${weights}" "${output}/HM3D/metrics.json"
}

summary_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --global-baseline "${GLOBAL_BASELINE}"
  --required-seed 42
  --required-seed 123
  --required-seed 777
  --output "${REPORT}"
)
for spec in "${parent_specs[@]}"; do
  IFS=$'\t' read -r seed authoritative_parent parent_weights <<< "${spec}"
  refreshed_parent="$(evaluate_parent_reliability "${seed}" "${authoritative_parent}" "${parent_weights}" | tail -n 1)"
  train_local_seed "${seed}" "${parent_weights}"
  candidate_spec="$(export_and_evaluate "${seed}" | tail -n 1)"
  IFS=$'\t' read -r candidate_weights candidate_metrics <<< "${candidate_spec}"
  summary_args+=(
    --seed "${seed}=${refreshed_parent}=${parent_weights}=${candidate_metrics}"
  )
done

set +e
.venv/bin/python scripts/summarize_local_confidence_multiseed.py "${summary_args[@]}"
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
echo "PHASE3W_LOCAL_CONFIDENCE_MULTISEED_COMPLETE summary_status=${summary_status}"
exit "${summary_status}"
