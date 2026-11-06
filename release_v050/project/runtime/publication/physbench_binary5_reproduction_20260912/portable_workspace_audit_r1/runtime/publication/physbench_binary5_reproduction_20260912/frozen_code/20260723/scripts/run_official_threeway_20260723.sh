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

POLICY="reports/official_threeway_20260723_policy.json"
CORE_MANIFEST="reports/provenance/official_threeway_20260723_core.sha256"
SUMMARY="scripts/summarize_official_threeway_20260723.py"
SCENES="configs/data_splits/hm3d_nav3r_v1_test.txt"
MVSPLAT_CKPT="mvsplat/checkpoints/re10k.ckpt"
MVSPLAT_CONFIG="mvsplat/config/model/encoder/costvolume_re10k.yaml"
ORIGINAL_WEIGHTS="weights/nav3r/model_mvsplat_prior.safetensors"
BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
BEST_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
ROOT="experiments/official_threeway_20260723"
REPORT="reports/official_threeway_comparison_20260723.json"
STATUS="${ROOT}/status"
LOCK="${ROOT}/lock"
COMPLETE="${ROOT}/COMPLETE"
FINAL_STATE="failed"

mkdir -p "${ROOT}"
if [[ -e "${REPORT}" || -e "${COMPLETE}" ]]; then
  echo "Official three-way comparison is already complete; refusing to rerun." >&2
  exit 3
fi
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Official three-way comparison is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS}" || true
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS}"

for required in \
  "${POLICY}" "${CORE_MANIFEST}" "${SUMMARY}" "${SCENES}" \
  "${MVSPLAT_CKPT}" "${MVSPLAT_CONFIG}" \
  "${ORIGINAL_WEIGHTS}" "${BASELINE_WEIGHTS}" "${BEST_WEIGHTS}"; do
  [[ -f "${required}" ]] || {
    echo "Missing three-way prerequisite: ${required}" >&2
    exit 1
  }
done
sha256sum --check --strict "${CORE_MANIFEST}"

.venv/bin/python - "${POLICY}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

policy = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if (
    policy.get("status")
    != "predeclared_before_threeway_official_evaluation"
    or policy.get("comparison_is_reporting_only") is not True
    or policy.get("model_selection_allowed") is not False
    or policy.get("training_or_tuning_after_results_allowed") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Official three-way policy is incomplete or changed")
fixed = policy["fixed_official_evaluation"]
if (
    fixed.get("one_run_per_model") is not True
    or fixed.get("no_checkpoint_search") is not True
    or fixed.get("no_hyperparameter_sweep") is not True
):
    raise SystemExit("Official three-way single-run policy is incomplete")
checks = (
    (Path(fixed["scene_manifest"]), fixed["scene_manifest_sha256"]),
    (Path(fixed["mvsplat_checkpoint"]), fixed["mvsplat_checkpoint_sha256"]),
    (
        Path(fixed["mvsplat_encoder_config"]),
        fixed["mvsplat_encoder_config_sha256"],
    ),
    (
        Path(policy["original_github_import"]["weights"]),
        policy["original_github_import"]["weights_sha256"],
    ),
    (
        Path(policy["project_phase1_baseline"]["weights"]),
        policy["project_phase1_baseline"]["weights_sha256"],
    ),
    (
        Path(policy["best_phase3am"]["weights"]),
        policy["best_phase3am"]["weights_sha256"],
    ),
    (
        Path(policy["best_phase3am"]["frozen_manifest"]),
        policy["best_phase3am"]["frozen_manifest_sha256"],
    ),
)
for path, expected in checks:
    if not path.is_file():
        raise SystemExit(f"Missing frozen artifact: {path}")
    digest = sha256_file(path)
    if digest != expected:
        raise SystemExit(f"Frozen artifact hash mismatch: {path}")
PY

COMMON=(
  --data_root data/processed_hm3d
  --split test
  --scene_list_file "${SCENES}"
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_ckpt "${MVSPLAT_CKPT}"
  --mvsplat_encoder_cfg "${MVSPLAT_CONFIG}"
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no-mvsplat_adaptive_depth
  --pose_noise_probability 0.0
  --pose_noise_translation_std 0.0
  --pose_noise_rotation_deg_std 0.0
  --geometry_camera_policy input_both
  --no_save_artifacts
)

run_model() {
  local label="$1"
  local weights="$2"
  local in_chans="$3"
  local confidence_mode="$4"
  local local_fusion="$5"
  local output="${ROOT}/${label}"
  if [[ -f "${output}/HM3D/metrics.json" ]]; then
    printf 'reusing_complete_model=%s pid=%s\n' "${label}" "$$" > "${STATUS}"
    return
  fi
  printf 'evaluating_model=%s pid=%s\n' "${label}" "$$" > "${STATUS}"
  local fusion_flag="--no-local_hint_fusion"
  if [[ "${local_fusion}" == "true" ]]; then
    fusion_flag="--local_hint_fusion"
  fi
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON[@]}" \
    --weights "${weights}" \
    --output_dir "${output}" \
    --in_chans "${in_chans}" \
    --hint_confidence_mode "${confidence_mode}" \
    "${fusion_flag}" \
    --local_hint_hidden_dim 64
}

run_model \
  original_github_import \
  "${ORIGINAL_WEIGHTS}" \
  5 binary false
run_model \
  project_phase1_baseline \
  "${BASELINE_WEIGHTS}" \
  5 binary false
run_model \
  best_phase3am \
  "${BEST_WEIGHTS}" \
  6 mask_confidence true

printf 'summarizing pid=%s\n' "$$" > "${STATUS}"
.venv/bin/python "${SUMMARY}" \
  --policy "${POLICY}" \
  --original "${ROOT}/original_github_import/HM3D/metrics.json" \
  --baseline "${ROOT}/project_phase1_baseline/HM3D/metrics.json" \
  --best "${ROOT}/best_phase3am/HM3D/metrics.json" \
  --output "${REPORT}"

FINAL_STATE="complete"
printf 'complete report=%s\n' "${REPORT}" > "${STATUS}"
printf 'complete\n' > "${COMPLETE}"
exit 0
