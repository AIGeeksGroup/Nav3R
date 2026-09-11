#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../.project-root" ]]; then
  cd "${SCRIPT_DIR}/.."
elif [[ -f "${SCRIPT_DIR}/../../.project-root" ]]; then
  cd "${SCRIPT_DIR}/../.."
else
  echo "Cannot locate Nav3R repository root from ${SCRIPT_DIR}" >&2
  exit 1
fi
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

FROZEN_MANIFEST="${1:-reports/frozen_reconstruction_candidate.json}"
OUTPUT_ROOT="experiments/recon_phase3_20260721/final_test"
LOCK_DIR="${OUTPUT_ROOT}.lock"
COMPLETE_MARKER="${OUTPUT_ROOT}/FINAL_TEST_COMPLETE"
BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
BASELINE_SHA256="a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed"

if [[ -e "${COMPLETE_MARKER}" ]]; then
  echo "Final reconstruction test was already completed; refusing to run twice." >&2
  exit 3
fi
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "Final reconstruction test is already claimed by another process." >&2
  exit 75
fi
cleanup() {
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

read -r CANDIDATE_WEIGHTS CANDIDATE_SHA256 < <(.venv/bin/python - "${FROZEN_MANIFEST}" <<'PY'
import json
import hashlib
import sys
from pathlib import Path

payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "frozen_reconstruction_candidate":
    raise SystemExit("Candidate is not frozen")
if payload.get("gates", {}).get("official_test_set_used") is not False:
    raise SystemExit("Frozen manifest does not prove test isolation")
sources = payload.get("sources", {})
hashes = payload.get("sha256", {})
for name, value in sources.items():
    path = Path(value)
    expected = hashes.get(name)
    if not path.is_file() or not expected:
        raise SystemExit(f"Frozen source is missing or unhashed: {name}={path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"Frozen source hash changed: {name}={path}")
print(payload["sources"]["weights"], payload["sha256"]["weights"])
PY
)

printf '%s  %s\n' "${BASELINE_SHA256}" "${BASELINE_WEIGHTS}" | sha256sum --check --status
printf '%s  %s\n' "${CANDIDATE_SHA256}" "${CANDIDATE_WEIGHTS}" | sha256sum --check --status

COMMON=(
  --data_root data/processed_hm3d
  --split test
  --scene_list_file configs/data_splits/hm3d_nav3r_v1_test.txt
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no-mvsplat_adaptive_depth
  --geometry_camera_policy input_both
  --no_save_artifacts
)

baseline_output="${OUTPUT_ROOT}/phase1_fixed_binary_input_both"
candidate_output="${OUTPUT_ROOT}/candidate"
if [[ ! -f "${baseline_output}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON[@]}" \
    --weights "${BASELINE_WEIGHTS}" \
    --output_dir "${baseline_output}" \
    --in_chans 5 \
    --hint_confidence_mode binary \
    --no-local_hint_fusion \
    --local_hint_hidden_dim 64
fi

if [[ ! -f "${candidate_output}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON[@]}" \
    --weights "${CANDIDATE_WEIGHTS}" \
    --output_dir "${candidate_output}" \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64
fi

set +e
.venv/bin/python scripts/summarize_final_reconstruction_test.py \
  --baseline "${baseline_output}/HM3D/metrics.json" \
  --candidate "${candidate_output}/HM3D/metrics.json" \
  --baseline-weights "${BASELINE_WEIGHTS}" \
  --frozen-manifest "${FROZEN_MANIFEST}" \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_test.txt \
  --output reports/phase3_final_reconstruction_test.json
summary_status=$?
set -e
if [[ "${summary_status}" -ne 0 && "${summary_status}" -ne 2 ]]; then
  exit "${summary_status}"
fi
printf 'summary_status=%s\n' "${summary_status}" > "${COMPLETE_MARKER}"
exit "${summary_status}"
