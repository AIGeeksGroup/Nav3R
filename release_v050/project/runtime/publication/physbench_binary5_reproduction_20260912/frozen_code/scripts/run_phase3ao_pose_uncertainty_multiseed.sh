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

GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
STAGE_A="reports/phase3an_pose_uncertainty_diagnostic.json"
STAGE_B="reports/phase3an_pose_uncertainty_local_confidence_seed42.json"
UNCERTAINTY_POLICY="reports/phase3an_pose_uncertainty_local_confidence_policy.json"
POLICY="reports/phase3ao_pose_uncertainty_local_confidence_multiseed_policy.json"
CORE_MANIFEST="reports/provenance/phase3ao_pose_uncertainty_multiseed_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
STATE_ROOT="experiments/recon_phase3_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
EXPORT_ROOT="experiments/phase3_train_20260721"
VARIANT="phase3ao_pose_uncertainty_local_confidence"
STEPS=100
REPORT="reports/phase3ao_pose_uncertainty_local_confidence_multiseed.json"
STATUS_FILE="${STATE_ROOT}/phase3ao_pose_uncertainty_local_confidence_multiseed.status"
LOCK="${STATE_ROOT}/phase3ao_pose_uncertainty_local_confidence_multiseed.lock"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ao is already claimed." >&2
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

for required in "${GLOBAL_REPORT}" "${STAGE_A}" "${STAGE_B}" \
  "${UNCERTAINTY_POLICY}" "${POLICY}" "${CORE_MANIFEST}" \
  "${SCENE_MANIFEST}" "${POSE_BANK}"; do
  [[ -f "${required}" ]] || {
    echo "Missing Phase3ao prerequisite: ${required}" >&2
    exit 1
  }
done
sha256sum --check --strict "${CORE_MANIFEST}"

mapfile -t parent_rows < <(
  .venv/bin/python - "${GLOBAL_REPORT}" "${STAGE_B}" "${POLICY}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

global_report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
stage_b = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
policy = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
if (
    global_report.get("all_seeds_eligible") is not True
    or set(map(int, global_report.get("required_seeds", []))) != {42, 123, 777}
    or global_report.get("official_test_set_used") is not False
    or global_report.get("camera_policy") != "input_both"
):
    raise SystemExit("Phase3ao requires accepted Phase3ah multiseed evidence")
if (
    stage_b.get("accepted") is not True
    or stage_b.get("official_test_set_used") is not False
    or stage_b.get("phase3an_pose_uncertainty_contract", {}).get("passed")
    is not True
):
    raise SystemExit("Phase3an Stage B did not authorize Phase3ao")
if (
    policy.get("status")
    != "predeclared_while_phase3an_stage_b_is_running"
    or set(map(int, policy.get("required_training_seeds", [])))
    != {42, 123, 777}
    or policy.get("no_hyperparameter_sweep") is not True
    or policy.get("official_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3ao policy is incomplete or changed")

def verify(path_value, digest):
    path = Path(path_value)
    if not path.is_file():
        raise SystemExit(f"Missing frozen artifact: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"Frozen artifact hash mismatch: {path}")
    return path

for seed in (42, 123, 777):
    parent = policy["parents"][str(seed)]
    weights = verify(parent["weights"], parent["weights_sha256"])
    clean = verify(parent["clean_metrics"], parent["clean_metrics_sha256"])
    provenance = global_report["seed_artifact_provenance"][str(seed)]
    if (
        Path(provenance["weights_path"]).resolve() != weights.resolve()
        or provenance["weights_sha256"] != parent["weights_sha256"]
    ):
        raise SystemExit(f"Phase3ao seed {seed} parent provenance mismatch")
    print(seed, weights, clean, sep="\t")
PY
)
if [[ "${#parent_rows[@]}" -ne 3 ]]; then
  echo "Phase3ao expected exactly three parent rows." >&2
  exit 1
fi

declare -A PARENT_WEIGHTS PARENT_CLEAN SEED_REPORTS
for row in "${parent_rows[@]}"; do
  IFS=$'\t' read -r seed weights clean <<< "${row}"
  PARENT_WEIGHTS[${seed}]="${weights}"
  PARENT_CLEAN[${seed}]="${clean}"
done

SEED42_CANDIDATE_WEIGHTS="$(
  .venv/bin/python - "${STAGE_B}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
record = report["artifacts"]["candidate_weights"]
path = Path(record["path"])
if (
    not path.is_file()
    or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
):
    raise SystemExit("Phase3an seed42 candidate weights failed provenance")
print(path)
PY
)"

seed42_report="reports/phase3ao_pose_uncertainty_local_confidence_seed42.json"
seed42_clean="${STATE_ROOT}/val_phase3_phase3an_pose_uncertainty_local_confidence_seed42_n100_step100_input_both/HM3D/metrics.json"
seed42_summary_args=(
  --training-seed 42
  --parent-clean "${PARENT_CLEAN[42]}"
  --candidate-clean "${seed42_clean}"
  --parent-weights "${PARENT_WEIGHTS[42]}"
  --candidate-weights "${SEED42_CANDIDATE_WEIGHTS}"
  --global-report "${GLOBAL_REPORT}"
  --scene-manifest "${SCENE_MANIFEST}"
  --stage-a "${STAGE_A}"
  --pose-uncertainty-policy "${UNCERTAINTY_POLICY}"
  --multiseed-policy "${POLICY}"
  --output "${seed42_report}"
)
for noise_seed in 20260721 20260722 20260723; do
  parent_metrics="${STATE_ROOT}/phase3ai_phase3ah_seed42_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
  candidate_metrics="${STATE_ROOT}/phase3an_seed42_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
  [[ -f "${parent_metrics}" && -f "${candidate_metrics}" ]] || {
    echo "Missing completed Phase3an seed42 metrics for noise ${noise_seed}" >&2
    exit 1
  }
  seed42_summary_args+=(
    --pair "${noise_seed}=${parent_metrics}=${candidate_metrics}"
  )
done
set +e
.venv/bin/python scripts/summarize_phase3ao_pose_uncertainty_seed.py \
  "${seed42_summary_args[@]}"
seed42_status=$?
set -e
if [[ "${seed42_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
  printf 'complete_no_candidate reason=seed42_stricter_phase3ao_gate report=%s\n' \
    "${seed42_report}" > "${STATUS_FILE}"
  exit 0
elif [[ "${seed42_status}" -ne 0 ]]; then
  exit "${seed42_status}"
fi
SEED_REPORTS[42]="${seed42_report}"

checkpoint_for_step100() {
  local run_name="$1"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${TRAIN_ROOT}/${run_name}/checkpoints" -maxdepth 1 \
      -name '*.ckpt' -print 2>/dev/null \
      | grep -E '[-=]0*100\.ckpt$' | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected one step100 checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

verify_training_config() {
  local run_name="$1"
  local seed="$2"
  local parent="$3"
  .venv/bin/python - \
    "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" \
    "${seed}" "${parent}" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
seed = int(sys.argv[2])
parent = Path(sys.argv[3]).resolve()
model = config["model"]
checks = {
    "seed": (int(config["seed"]), seed),
    "limit_train_batches": (int(config["trainer"]["limit_train_batches"]), 100),
    "max_epochs": (int(config["trainer"]["max_epochs"]), 1),
    "freeze": (model["net"]["freeze"], "local_hint_gate"),
    "sampling": (model["nav3r_pose_residual_sampling"], "trajectory"),
    "probability": (float(model["nav3r_pose_noise_probability"]), 0.5),
    "scale": (float(model["nav3r_pose_residual_scale"]), 0.1),
    "target": (
        model["nav3r_local_gate_target_aggregation"], "patch_mean_error"
    ),
    "calibration": (
        float(model["nav3r_local_gate_calibration_weight"]), 0.05
    ),
    "reliability_scale": (
        float(model["nav3r_local_gate_reliability_scale"]), 0.10
    ),
    "lr": (float(model["optimizer"]["lr"]), 1e-4),
    "ratios": (bool(model["scheduler_preserve_group_ratios"]), True),
    "net_uncertainty": (bool(model["net"]["pose_uncertainty_fusion"]), True),
    "module_uncertainty": (
        bool(model["nav3r_pose_uncertainty_fusion"]), True
    ),
    "translation_reference": (
        float(model["nav3r_pose_uncertainty_translation_reference"]),
        0.626469722201914,
    ),
    "rotation_reference": (
        float(model["nav3r_pose_uncertainty_rotation_reference_deg"]),
        16.9579819781286,
    ),
    "minimum_scale": (
        float(model["nav3r_pose_uncertainty_min_scale"]), 0.2
    ),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(
            f"Phase3ao training config mismatch {name}: "
            f"{actual!r} != {expected!r}"
        )
if Path(model["pretrained"]).resolve() != parent:
    raise SystemExit("Phase3ao training parent mismatch")
PY
}

train_and_export() {
  local seed="$1"
  local parent="$2"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  if ! checkpoint_for_step100 "${run_name}" >/dev/null 2>&1; then
    [[ ! -d "${TRAIN_ROOT}/${run_name}" ]] || {
      echo "Partial Phase3ao training directory exists: ${run_name}" >&2
      exit 1
    }
    printf 'training seed=%s horizon=100 explicit_pose_uncertainty=true pid=%s\n' \
      "${seed}" "$$" > "${STATUS_FILE}"
    PHASE3_PRETRAINED="${parent}" \
    PHASE3_VARIANT="${VARIANT}" \
    PHASE3_STEPS=100 \
    PHASE3_CHECKPOINT_INTERVAL=100 \
    PHASE3_COVERAGE_WEIGHT=0.10 \
    PHASE3_COVERAGE_NORMALIZATION=origin_scale \
    PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
    PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
    PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
    PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
    PHASE3_ANTI_FORGETTING_WEIGHT=0.0 \
    PHASE3_ANTI_FORGETTING_MODE=relative_rms \
    PHASE3_LEARNING_RATE=1e-4 \
    PHASE3_CAMERA_LR_MULTIPLIER=1.0 \
    PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
    PHASE3_SCHEDULER_WARMUP_START_LR=1e-5 \
    PHASE3_SCHEDULER_ETA_MIN=1e-5 \
    PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
    PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT=0.05 \
    PHASE3_LOCAL_GATE_RELIABILITY_SCALE=0.10 \
    PHASE3_LOCAL_GATE_TARGET_AGGREGATION=patch_mean_error \
    PHASE3_POSE_RESIDUAL_SAMPLING=trajectory \
    PHASE3_POSE_UNCERTAINTY_FUSION=true \
    PHASE3_POSE_UNCERTAINTY_TRANSLATION_REFERENCE=0.626469722201914 \
    PHASE3_POSE_UNCERTAINTY_ROTATION_REFERENCE_DEG=16.9579819781286 \
    PHASE3_POSE_UNCERTAINTY_MIN_SCALE=0.2 \
    PHASE3_FREEZE_MODE=local_hint_gate \
    PHASE3_DETERMINISTIC=true \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      bash scripts/run_phase3_optimization.sh train-long "${seed}"
  fi
  local checkpoint
  checkpoint="$(checkpoint_for_step100 "${run_name}")"
  verify_training_config "${run_name}" "${seed}" "${parent}"
  local export_dir="${EXPORT_ROOT}/${run_name}_step100"
  local weights="${export_dir}/model.safetensors"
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
  cp "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" \
    "${export_dir}/training_config.yaml"
  sha256sum "${checkpoint}" "${weights}" \
    "${export_dir}/training_config.yaml" > "${export_dir}/provenance.sha256"
  printf '%s\n' "${weights}"
}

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
  --in_chans 6
  --hint_confidence_mode mask_confidence
  --local_hint_fusion
  --local_hint_hidden_dim 64
  --pose_uncertainty_local_fusion
  --pose_uncertainty_translation_reference 0.626469722201914
  --pose_uncertainty_rotation_reference_deg 16.9579819781286
  --pose_uncertainty_min_scale 0.2
  --no_save_artifacts
)

for training_seed in 123 777; do
  weights="$(train_and_export \
    "${training_seed}" "${PARENT_WEIGHTS[${training_seed}]}" | tail -n 1)"
  run_name="phase3_${VARIANT}_seed${training_seed}_n${STEPS}"
  clean_output="${STATE_ROOT}/val_${run_name}_step100_input_both"
  printf 'evaluating clean seed=%s step=100 pid=%s\n' \
    "${training_seed}" "$$" > "${STATUS_FILE}"
  if [[ ! -f "${clean_output}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${common[@]}" \
      --weights "${weights}" \
      --output_dir "${clean_output}"
  fi

  seed_report="reports/phase3ao_pose_uncertainty_local_confidence_seed${training_seed}.json"
  summary_args=(
    --training-seed "${training_seed}"
    --parent-clean "${PARENT_CLEAN[${training_seed}]}"
    --candidate-clean "${clean_output}/HM3D/metrics.json"
    --parent-weights "${PARENT_WEIGHTS[${training_seed}]}"
    --candidate-weights "${weights}"
    --global-report "${GLOBAL_REPORT}"
    --scene-manifest "${SCENE_MANIFEST}"
    --stage-a "${STAGE_A}"
    --pose-uncertainty-policy "${UNCERTAINTY_POLICY}"
    --multiseed-policy "${POLICY}"
    --output "${seed_report}"
  )
  for noise_seed in 20260721 20260722 20260723; do
    candidate_output="${STATE_ROOT}/phase3ao_seed${training_seed}_trajectory_s0p1_noise${noise_seed}"
    printf 'evaluating trajectory training_seed=%s noise_seed=%s pid=%s\n' \
      "${training_seed}" "${noise_seed}" "$$" > "${STATUS_FILE}"
    if [[ ! -f "${candidate_output}/HM3D/metrics.json" ]]; then
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
        "${common[@]}" \
        --weights "${weights}" \
        --pose_residual_bank "${POSE_BANK}" \
        --pose_residual_sampling trajectory \
        --pose_residual_scale 0.1 \
        --pose_noise_probability 1.0 \
        --pose_noise_seed "${noise_seed}" \
        --output_dir "${candidate_output}"
    fi
    parent_metrics="${STATE_ROOT}/phase3am_phase3ah_seed${training_seed}_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
    [[ -f "${parent_metrics}" ]] || {
      echo "Missing Phase3ao parent metrics: ${parent_metrics}" >&2
      exit 1
    }
    summary_args+=(
      --pair "${noise_seed}=${parent_metrics}=${candidate_output}/HM3D/metrics.json"
    )
  done
  set +e
  .venv/bin/python scripts/summarize_phase3ao_pose_uncertainty_seed.py \
    "${summary_args[@]}"
  seed_status=$?
  set -e
  if [[ "${seed_status}" -ne 0 && "${seed_status}" -ne 2 ]]; then
    exit "${seed_status}"
  fi
  SEED_REPORTS[${training_seed}]="${seed_report}"
done

set +e
.venv/bin/python scripts/summarize_phase3ao_pose_uncertainty_multiseed.py \
  --policy "${POLICY}" \
  --seed "42=${SEED_REPORTS[42]}" \
  --seed "123=${SEED_REPORTS[123]}" \
  --seed "777=${SEED_REPORTS[777]}" \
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
