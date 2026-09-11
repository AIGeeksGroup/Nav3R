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

POLICY="reports/phase3aq_external_blind_reconstruction_policy.json"
MANIFEST="configs/data_splits/nav3r_external_blind_v1.json"
CORE_MANIFEST="reports/provenance/phase3aq_external_blind_reconstruction_core.sha256"
BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
CANDIDATE_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
MVSPLAT_CKPT="mvsplat/checkpoints/re10k.ckpt"
MVSPLAT_CONFIG="mvsplat/config/model/encoder/costvolume_re10k.yaml"
ROOT="experiments/external_blind_phase3aq"
BASELINE_ROOT="${ROOT}/same_policy_phase1"
CANDIDATE_ROOT="${ROOT}/phase3am"
REPORT="reports/phase3aq_external_blind_reconstruction.json"
STATUS_FILE="${ROOT}/status"
LOCK="${ROOT}/lock"
FINAL_STATE=failed

mkdir -p "${ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3aq external blind evaluation is already claimed." >&2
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

for required in "${POLICY}" "${MANIFEST}" "${CORE_MANIFEST}" \
  "${BASELINE_WEIGHTS}" "${CANDIDATE_WEIGHTS}" \
  "${MVSPLAT_CKPT}" "${MVSPLAT_CONFIG}"; do
  [[ -f "${required}" ]] || {
    echo "Missing Phase3aq prerequisite: ${required}" >&2
    exit 1
  }
done
sha256sum --check --strict "${CORE_MANIFEST}"

.venv/bin/python - "${POLICY}" "${MANIFEST}" \
  "${BASELINE_WEIGHTS}" "${CANDIDATE_WEIGHTS}" \
  "${MVSPLAT_CKPT}" "${MVSPLAT_CONFIG}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

policy = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest = Path(sys.argv[2])
baseline = Path(sys.argv[3])
candidate = Path(sys.argv[4])
mvsplat_ckpt = Path(sys.argv[5])
mvsplat_config = Path(sys.argv[6])
if (
    policy.get("status")
    != "predeclared_before_external_evaluator_changes_or_first_model_evaluation"
    or policy.get("external_manifest_sha256")
    != hashlib.sha256(manifest.read_bytes()).hexdigest()
    or policy["fixed_evaluation"].get("one_evaluation_per_model") is not True
    or policy["fixed_evaluation"].get("no_checkpoint_search") is not True
    or policy["fixed_evaluation"].get("no_hyperparameter_sweep") is not True
    or policy.get("official_hm3d_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3aq policy is incomplete or changed")
for name, path in (("same_policy_phase1_baseline", baseline), ("phase3am_candidate", candidate)):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != policy["models"][name]["weights_sha256"]:
        raise SystemExit(f"Phase3aq {name} weights hash mismatch")
for path, key in (
    (mvsplat_ckpt, "mvsplat_checkpoint_sha256"),
    (mvsplat_config, "mvsplat_encoder_config_sha256"),
):
    if hashlib.sha256(path.read_bytes()).hexdigest() != policy["fixed_evaluation"][key]:
        raise SystemExit(f"Phase3aq artifact hash mismatch: {path}")
PY

common=(
  --external_manifest "${MANIFEST}"
  --datasets 7scenes NRGBD
  --root_7scenes data/7scenes
  --root_nrgbd data/neural_rgbd
  --size 518
  --revisit 1
  --mode causal
  --prior_source mvsplat
  --mvsplat_ckpt "${MVSPLAT_CKPT}"
  --mvsplat_encoder_cfg "${MVSPLAT_CONFIG}"
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --no-mvsplat_adaptive_depth
  --point_outlier_quantile 0.99
  --geometry_camera_policy input_both
  --icp_threshold 0.1
  --no_save_artifacts
)

if [[ ! -f "${BASELINE_ROOT}/completed.json" ]]; then
  printf 'evaluating model=baseline datasets=7scenes,NRGBD pid=%s\n' \
    "$$" > "${STATUS_FILE}"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
    nav3r/eval/out_of_domain_mv_recon.py \
    "${common[@]}" \
    --weights "${BASELINE_WEIGHTS}" \
    --output_dir "${BASELINE_ROOT}" \
    --in_chans 5 \
    --hint_confidence_mode binary \
    --no-local_hint_fusion
fi

if [[ ! -f "${CANDIDATE_ROOT}/completed.json" ]]; then
  printf 'evaluating model=phase3am datasets=7scenes,NRGBD pid=%s\n' \
    "$$" > "${STATUS_FILE}"
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
    nav3r/eval/out_of_domain_mv_recon.py \
    "${common[@]}" \
    --weights "${CANDIDATE_WEIGHTS}" \
    --output_dir "${CANDIDATE_ROOT}" \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64
fi

set +e
.venv/bin/python scripts/summarize_phase3aq_external_blind_reconstruction.py \
  --policy "${POLICY}" \
  --manifest "${MANIFEST}" \
  --baseline-root "${BASELINE_ROOT}" \
  --candidate-root "${CANDIDATE_ROOT}" \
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
