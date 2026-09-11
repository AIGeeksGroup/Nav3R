#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
CORE_MANIFEST="reports/provenance/phase3aj_patch_mean_local_confidence_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
STATE_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
VARIANT="phase3aj_patch_mean_local_confidence"
STEPS=100
INTERVAL=25
LEARNING_RATE=1e-4
CALIBRATION_WEIGHT=0.05
RELIABILITY_SCALE=0.10
CALIBRATION_TARGET_AGGREGATION="patch_mean_error"
SEED42_SELECTION="reports/phase3aj_patch_mean_local_confidence_seed42_selection.json"
REPORT="reports/phase3aj_patch_mean_local_confidence_multiseed.json"
STATUS_FILE="${STATE_ROOT}/phase3aj_patch_mean_local_confidence_multiseed.status"
LOCK="${STATE_ROOT}/phase3aj_patch_mean_local_confidence_multiseed.lock"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3aj input-camera local-confidence run is already claimed." >&2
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

for required in "${GLOBAL_REPORT}" "${CORE_MANIFEST}" "${SCENE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3aj prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

mapfile -t audited_inputs < <(.venv/bin/python - "${GLOBAL_REPORT}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
payload = json.loads(report_path.read_text(encoding="utf-8"))
if payload.get("all_seeds_eligible") is not True:
    raise SystemExit("Phase3aj requires an accepted input-camera global report")
if set(map(str, payload.get("required_seeds", []))) != {"42", "123", "777"}:
    raise SystemExit("Global report does not enforce exactly seeds 42/123/777")
if payload.get("official_test_set_used") is not False:
    raise SystemExit("Global report does not prove official-test isolation")
policy = payload.get("camera_policy")
if policy not in {"input_extrinsics", "input_both"}:
    raise SystemExit(f"Unsupported global camera policy: {policy!r}")

def verify(record, path_key, hash_key):
    path = Path(record[path_key])
    if not path.is_file():
        raise SystemExit(f"Missing frozen artifact: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != record[hash_key]:
        raise SystemExit(f"Frozen artifact hash mismatch: {path}")
    return path

baseline = verify(payload["baseline_provenance"], "metrics_path", "metrics_sha256")
print("meta", policy, baseline, sep="\t")
for seed in (42, 123, 777):
    record = payload["seed_artifact_provenance"][str(seed)]
    metrics = verify(record, "metrics_path", "metrics_sha256")
    weights = verify(record, "weights_path", "weights_sha256")
    config = json.loads(metrics.with_name("run_config.json").read_text(encoding="utf-8"))
    if Path(config.get("weights", "")).resolve() != weights.resolve():
        raise SystemExit(f"Seed {seed} metrics do not resolve to frozen weights")
    if config.get("geometry_camera_policy") != policy:
        raise SystemExit(f"Seed {seed} camera policy mismatch")
    print(seed, metrics, weights, sep="\t")
PY
)
if [[ "${#audited_inputs[@]}" -ne 4 ]]; then
  echo "Phase3aj expected one metadata row and three parent rows." >&2
  exit 1
fi
IFS=$'\t' read -r meta CAMERA_POLICY BASELINE_METRICS <<< "${audited_inputs[0]}"
[[ "${meta}" == meta ]] || { echo "Invalid Phase3aj metadata row." >&2; exit 1; }
parent_specs=("${audited_inputs[@]:1}")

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
    "${LEARNING_RATE}" "${CALIBRATION_WEIGHT}" "${RELIABILITY_SCALE}" \
    "${CALIBRATION_TARGET_AGGREGATION}" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
seed, steps = int(sys.argv[2]), int(sys.argv[3])
parent = Path(sys.argv[4]).resolve()
learning_rate, calibration, reliability = map(float, sys.argv[5:8])
target_aggregation = sys.argv[8]
model = config["model"]
checks = {
    "seed": (int(config["seed"]), seed),
    "trainer.limit_train_batches": (int(config["trainer"]["limit_train_batches"]), steps),
    "trainer.max_epochs": (int(config["trainer"]["max_epochs"]), 1),
    "model.net.freeze": (model["net"]["freeze"], "local_hint_gate"),
    "model.scheduler_preserve_group_ratios": (bool(model["scheduler_preserve_group_ratios"]), True),
    "model.optimizer.lr": (float(model["optimizer"]["lr"]), learning_rate),
    "model.nav3r_local_gate_calibration_weight": (
        float(model["nav3r_local_gate_calibration_weight"]), calibration
    ),
    "model.nav3r_local_gate_reliability_scale": (
        float(model["nav3r_local_gate_reliability_scale"]), reliability
    ),
    "model.nav3r_local_gate_target_aggregation": (
        model["nav3r_local_gate_target_aggregation"], target_aggregation
    ),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(f"Training config mismatch {name}: {actual!r} != {expected!r}")
if Path(model["pretrained"]).resolve() != parent:
    raise SystemExit("Phase3aj training parent mismatch")
PY
}

train_seed() {
  local seed="$1"
  local parent_weights="$2"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  if checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null 2>&1; then
    for step in $(seq "${INTERVAL}" "${INTERVAL}" "${STEPS}"); do
      checkpoint_for_step "${run_name}" "${step}" >/dev/null
    done
    verify_training_config "${run_name}" "${seed}" "${parent_weights}"
    return
  fi
  if [[ -d "${TRAIN_ROOT}/${run_name}" ]]; then
    echo "Partial Phase3aj training directory exists: ${run_name}" >&2
    exit 1
  fi
  PHASE3_PRETRAINED="${parent_weights}" \
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${STEPS}" \
  PHASE3_CHECKPOINT_INTERVAL="${INTERVAL}" \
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
  PHASE3_LOCAL_GATE_TARGET_AGGREGATION="${CALIBRATION_TARGET_AGGREGATION}" \
  PHASE3_FREEZE_MODE=local_hint_gate \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"
  for step in $(seq "${INTERVAL}" "${INTERVAL}" "${STEPS}"); do
    checkpoint_for_step "${run_name}" "${step}" >/dev/null
  done
  verify_training_config "${run_name}" "${seed}" "${parent_weights}"
}

export_and_evaluate() {
  local seed="$1"
  local step="$2"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  local checkpoint
  checkpoint="$(checkpoint_for_step "${run_name}" "${step}")"
  local export_dir="${EXPORT_ROOT}/${run_name}_step${step}"
  local weights="${export_dir}/model.safetensors"
  local output="${STATE_ROOT}/val_${run_name}_step${step}_${CAMERA_POLICY}"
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
  cp "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" "${export_dir}/training_config.yaml"
  sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
    > "${export_dir}/provenance.sha256"
  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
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
      --geometry_camera_policy "${CAMERA_POLICY}" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      --weights "${weights}" \
      --output_dir "${output}" \
      --no_save_artifacts
  fi
  printf '%s\t%s\n' "${weights}" "${output}/HM3D/metrics.json"
}

declare -A PARENT_METRICS PARENT_WEIGHTS CANDIDATE_METRICS
for spec in "${parent_specs[@]}"; do
  IFS=$'\t' read -r seed metrics weights <<< "${spec}"
  PARENT_METRICS[${seed}]="${metrics}"
  PARENT_WEIGHTS[${seed}]="${weights}"
done

printf 'training_seed=42 pid=%s horizon=%s policy=%s\n' \
  "$$" "${STEPS}" "${CAMERA_POLICY}" > "${STATUS_FILE}"
train_seed 42 "${PARENT_WEIGHTS[42]}"
selection_args=(
  --scene-manifest "${SCENE_MANIFEST}"
  --camera-policy "${CAMERA_POLICY}"
  --baseline "${BASELINE_METRICS}"
  --parent "${PARENT_METRICS[42]}"
  --calibration-target-aggregation "${CALIBRATION_TARGET_AGGREGATION}"
  --output "${SEED42_SELECTION}"
)
for step in $(seq "${INTERVAL}" "${INTERVAL}" "${STEPS}"); do
  printf 'evaluating_seed=42 step=%s pid=%s policy=%s\n' \
    "${step}" "$$" "${CAMERA_POLICY}" > "${STATUS_FILE}"
  evaluated="$(export_and_evaluate 42 "${step}" | tail -n 1)"
  IFS=$'\t' read -r weights metrics <<< "${evaluated}"
  selection_args+=(--candidate "step${step}=${metrics}")
done
set +e
.venv/bin/python scripts/select_input_camera_local_confidence.py "${selection_args[@]}"
selection_status=$?
set -e
if [[ "${selection_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
  printf 'complete_no_candidate seed=42 report=%s\n' "${SEED42_SELECTION}" > "${STATUS_FILE}"
  exit 2
elif [[ "${selection_status}" -ne 0 ]]; then
  exit "${selection_status}"
fi
selected_step="$(.venv/bin/python - "${SEED42_SELECTION}" <<'PY'
import json, sys
selected = json.load(open(sys.argv[1], encoding="utf-8"))["selected"]
if not selected.startswith("step"):
    raise SystemExit("Invalid selected checkpoint")
print(int(selected.removeprefix("step")))
PY
)"
CANDIDATE_METRICS[42]="${STATE_ROOT}/val_phase3_${VARIANT}_seed42_n${STEPS}_step${selected_step}_${CAMERA_POLICY}/HM3D/metrics.json"

for seed in 123 777; do
  printf 'training_seed=%s pid=%s horizon=%s selected_step=%s policy=%s\n' \
    "${seed}" "$$" "${STEPS}" "${selected_step}" "${CAMERA_POLICY}" > "${STATUS_FILE}"
  train_seed "${seed}" "${PARENT_WEIGHTS[${seed}]}"
  evaluated="$(export_and_evaluate "${seed}" "${selected_step}" | tail -n 1)"
  IFS=$'\t' read -r weights metrics <<< "${evaluated}"
  CANDIDATE_METRICS[${seed}]="${metrics}"
done

summary_args=(
  --global-report "${GLOBAL_REPORT}"
  --seed42-selection "${SEED42_SELECTION}"
  --scene-manifest "${SCENE_MANIFEST}"
  --calibration-target-aggregation "${CALIBRATION_TARGET_AGGREGATION}"
  --output "${REPORT}"
)
for seed in 42 123 777; do
  summary_args+=(--candidate "${seed}=${CANDIDATE_METRICS[${seed}]}")
done
set +e
.venv/bin/python scripts/summarize_input_camera_local_confidence_multiseed.py \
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
printf '%s selected_step=%s report=%s\n' \
  "${FINAL_STATE}" "${selected_step}" "${REPORT}" > "${STATUS_FILE}"
exit "${summary_status}"

