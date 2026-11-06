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

SELECTION="${PHASE3Y_SELECTION_REPORT:-reports/phase3_phase3y_accum2_ratio_preserved_global_seed42_n1000_checkpoint_selection.json}"
CORE_MANIFEST="${PHASE3Y_MULTI_CORE_HASH_MANIFEST:?Set the frozen Phase3y multi-seed core manifest}"
BASELINE="experiments/recon_phase3_20260721/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
PARENT_WEIGHTS="experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors"
VARIANT="phase3y_accum2_ratio_preserved_global"
TRAIN_BATCHES=1000
ACCUMULATE=2
EXPECTED_UPDATES=500
CHECKPOINT_INTERVAL=50
TRAIN_ROOT="logs/phase3_train/runs"
EXPORT_ROOT="experiments/phase3_train_20260721"
EVAL_ROOT="experiments/recon_phase3_20260721"
REPORT="reports/phase3y_selected_multiseed.json"
STATUS_FILE="${EVAL_ROOT}/phase3y_selected_multiseed.status"
LOCK="${EVAL_ROOT}/phase3y_selected_multiseed.lock"
FINAL_STATE="failed"

mkdir -p "${EVAL_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3y multi-seed replication is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${SELECTION}" "${CORE_MANIFEST}" "${BASELINE}" "${PARENT_WEIGHTS}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3y multi-seed input: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
for required_manifest_path in \
  "${BASH_SOURCE[0]}" "${SELECTION}" "${BASELINE}" "${PARENT_WEIGHTS}" \
  nav3r/training_controls.py nav3r/confidence.py \
  stream3r/models/components/aggregator/streamaggregator.py \
  nav3r/eval/in_domain.py stream3r/models/stream3r.py \
  stream3r/models/multiview_dust3r_module.py \
  configs/experiment/nav3r/nav3r.yaml scripts/run_phase3_optimization.sh \
  scripts/summarize_phase3_multiseed.py scripts/select_phase3_candidate.py; do
  if ! awk -v target="${required_manifest_path}" \
    '$2 == target { found=1 } END { exit !found }' "${CORE_MANIFEST}"; then
    echo "Phase3y multi-seed core manifest omits ${required_manifest_path}" >&2
    exit 1
  fi
done

selected_step="$(.venv/bin/python - "${SELECTION}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
policy = payload.get("policy", {})
if payload.get("selection_split") != "HM3D scans_train held-out validation scenes":
    raise SystemExit("Phase3y selection does not use the held-out validation split")
if policy.get("test_set_used_for_selection") is not False:
    raise SystemExit("Phase3y selection does not prove official-test isolation")
if policy.get("require_metric_anchored") is not True:
    raise SystemExit("Phase3y selection did not require metric-anchored geometry")
if abs(float(policy.get("minimum_raw_accuracy_or_completeness_improvement", -1)) - 0.02) > 1e-12:
    raise SystemExit("Phase3y selection does not enforce 2% material raw improvement")
selected = payload.get("selected")
if not isinstance(selected, str) or not selected.startswith("step"):
    raise SystemExit("Phase3y seed42 has no selected checkpoint")
record = next(
    (item for item in payload.get("candidates", []) if item.get("name") == selected),
    None,
)
if record is None or record.get("eligible") is not True:
    raise SystemExit("Phase3y selected checkpoint is not eligible")
print(int(selected.removeprefix("step")))
PY
)"
if (( selected_step < CHECKPOINT_INTERVAL || selected_step > EXPECTED_UPDATES \
      || selected_step % CHECKPOINT_INTERVAL != 0 )); then
  echo "Invalid Phase3y selected step: ${selected_step}" >&2
  exit 1
fi
printf 'running pid=%s selected_step=%s seeds=42,123,777\n' \
  "$$" "${selected_step}" > "${STATUS_FILE}"

run_name_for_seed() {
  printf 'phase3_%s_seed%s_n%s\n' "${VARIANT}" "$1" "${TRAIN_BATCHES}"
}

seed42_run_name="$(run_name_for_seed 42)"
seed42_metrics="${EVAL_ROOT}/val_${seed42_run_name}_step${selected_step}/HM3D/metrics.json"
seed42_config="${EVAL_ROOT}/val_${seed42_run_name}_step${selected_step}/HM3D/run_config.json"
seed42_weights="${EXPORT_ROOT}/${seed42_run_name}_step${selected_step}/model.safetensors"
for required_seed42_artifact in \
  "${seed42_metrics}" "${seed42_config}" "${seed42_weights}"; do
  [[ -f "${required_seed42_artifact}" ]] || {
    echo "Missing selected seed42 artifact: ${required_seed42_artifact}" >&2
    exit 1
  }
  if ! awk -v target="${required_seed42_artifact}" \
    '$2 == target { found=1 } END { exit !found }' "${CORE_MANIFEST}"; then
    echo "Phase3y core manifest omits selected artifact ${required_seed42_artifact}" >&2
    exit 1
  fi
done
.venv/bin/python - "${SELECTION}" "${seed42_metrics}" "${seed42_weights}" \
  "${selected_step}" "${BASELINE}" <<'PY'
import json
import sys
from pathlib import Path

selection_path, metrics_path, weights_path = map(Path, sys.argv[1:4])
selected_name = f"step{int(sys.argv[4])}"
baseline_path = Path(sys.argv[5])
selection = json.loads(selection_path.read_text(encoding="utf-8"))
metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
selection_baseline = (selection.get("baseline") or {}).get("metrics", {})
baseline_mean = baseline_payload.get("mean", {})
baseline_mismatch = [
    key
    for key, value in selection_baseline.items()
    if key not in baseline_mean
    or abs(float(value) - float(baseline_mean[key])) > 1e-12
]
if not selection_baseline or baseline_mismatch:
    raise SystemExit(
        f"Phase3y selection baseline differs from the frozen baseline: {baseline_mismatch}"
    )
record = next(item for item in selection["candidates"] if item["name"] == selected_name)
recorded_metrics = record["metrics"]
actual_metrics = metrics_payload["mean"]
missing = sorted(set(recorded_metrics) - set(actual_metrics))
if missing:
    raise SystemExit(f"Selected seed42 metrics file is missing fields: {missing}")
mismatched = [
    key
    for key, value in recorded_metrics.items()
    if isinstance(value, (int, float))
    and abs(float(value) - float(actual_metrics[key])) > 1e-12
]
if mismatched:
    raise SystemExit(f"Selected seed42 metrics differ from selection report: {mismatched}")
config = json.loads(metrics_path.with_name("run_config.json").read_text(encoding="utf-8"))
if config.get("split") != "train":
    raise SystemExit("Selected seed42 metrics are not held-out train validation")
if Path(config.get("weights", "")).resolve() != weights_path.resolve():
    raise SystemExit("Selected seed42 metrics belong to different weights")
PY

checkpoint_for_step() {
  local run_name="$1"
  local wanted_step="$2"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${TRAIN_ROOT}/${run_name}/checkpoints" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -E "[-=]0*${wanted_step}\\.ckpt$" | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected one step-${wanted_step} checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

verify_training_run() {
  local seed="$1"
  local run_name
  run_name="$(run_name_for_seed "${seed}")"
  .venv/bin/python - \
    "${TRAIN_ROOT}/${run_name}/.hydra/config.yaml" \
    "${TRAIN_ROOT}/${run_name}/checkpoints" \
    "${seed}" "${TRAIN_BATCHES}" "${ACCUMULATE}" \
    "${EXPECTED_UPDATES}" "${CHECKPOINT_INTERVAL}" "${PARENT_WEIGHTS}" <<'PY'
import re
import sys
from pathlib import Path

import yaml

config_path, checkpoint_dir = map(Path, sys.argv[1:3])
seed, train_batches, accumulation, expected_updates, interval = map(int, sys.argv[3:8])
parent = Path(sys.argv[8]).resolve()
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
model = config["model"]
checks = {
    "seed": (int(config["seed"]), seed),
    "trainer.limit_train_batches": (
        int(config["trainer"]["limit_train_batches"]), train_batches
    ),
    "trainer.accumulate_grad_batches": (
        int(config["trainer"]["accumulate_grad_batches"]), accumulation
    ),
    "trainer.max_epochs": (int(config["trainer"]["max_epochs"]), 1),
    "model.net.freeze": (model["net"]["freeze"], "hint_camera_depth_no_local"),
    "model.scheduler_preserve_group_ratios": (
        bool(model["scheduler_preserve_group_ratios"]), True
    ),
    "model.optimizer.lr": (float(model["optimizer"]["lr"]), 5e-6),
    "model.camera_head_lr_multiplier": (
        float(model["camera_head_lr_multiplier"]), 0.30
    ),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(f"Phase3y config mismatch {name}: {actual!r} != {expected!r}")
if Path(model["pretrained"]).resolve() != parent:
    raise SystemExit("Phase3y parent weights changed")
steps = set()
for path in checkpoint_dir.glob("*.ckpt"):
    match = re.search(r"[-=](\d+)\.ckpt$", path.name)
    if match:
        steps.add(int(match.group(1)))
expected = set(range(interval, expected_updates + 1, interval))
if steps != expected:
    raise SystemExit(f"Phase3y checkpoint grid mismatch: {sorted(steps)} != {sorted(expected)}")
PY
}

train_seed() {
  local seed="$1"
  local run_name
  run_name="$(run_name_for_seed "${seed}")"
  if checkpoint_for_step "${run_name}" "${EXPECTED_UPDATES}" >/dev/null 2>&1; then
    checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
    verify_training_run "${seed}"
    return
  fi
  if [[ -d "${TRAIN_ROOT}/${run_name}" ]]; then
    echo "Partial Phase3y run exists: ${run_name}" >&2
    exit 1
  fi
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${TRAIN_BATCHES}" \
  PHASE3_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}" \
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
  PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
  PHASE3_ACCUMULATE_GRAD_BATCHES="${ACCUMULATE}" \
  PHASE3_FREEZE_MODE=hint_camera_depth_no_local \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"
  verify_training_run "${seed}"
}

export_and_evaluate() {
  local seed="$1"
  local run_name checkpoint export_dir weights output config
  run_name="$(run_name_for_seed "${seed}")"
  checkpoint="$(checkpoint_for_step "${run_name}" "${selected_step}")"
  export_dir="${EXPORT_ROOT}/${run_name}_step${selected_step}"
  weights="${export_dir}/model.safetensors"
  output="${EVAL_ROOT}/val_${run_name}_step${selected_step}"
  config="${TRAIN_ROOT}/${run_name}/.hydra/config.yaml"
  mkdir -p "${export_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" --verify_strict \
      --in_chans 6 --local_hint_fusion --local_hint_hidden_dim 64
  fi
  cp "${config}" "${export_dir}/training_config.yaml"
  sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
    > "${export_dir}/provenance.sha256"
  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d --split train \
      --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt \
      --kf_every 1 --max_views 8 --prior_source mvsplat \
      --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 \
      --in_chans 6 --hint_confidence_mode mask_confidence \
      --local_hint_fusion --local_hint_hidden_dim 64 \
      --no-mvsplat_adaptive_depth --weights "${weights}" \
      --output_dir "${output}" --no_save_artifacts
  fi
}

for seed in 42 123 777; do
  train_seed "${seed}"
  export_and_evaluate "${seed}"
done

summary_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "${BASELINE}"
  --require-metric-anchored
  --required-seed 42 --required-seed 123 --required-seed 777
  --output "${REPORT}"
)
for seed in 42 123 777; do
  run_name="$(run_name_for_seed "${seed}")"
  metrics="${EVAL_ROOT}/val_${run_name}_step${selected_step}/HM3D/metrics.json"
  [[ -f "${metrics}" ]] || { echo "Missing Phase3y seed metrics: ${metrics}" >&2; exit 1; }
  summary_args+=(--seed "${seed}=${metrics}")
done

set +e
.venv/bin/python scripts/summarize_phase3_multiseed.py "${summary_args[@]}"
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
echo "PHASE3Y_SELECTED_MULTISEED_COMPLETE summary_status=${summary_status}"
exit "${summary_status}"
