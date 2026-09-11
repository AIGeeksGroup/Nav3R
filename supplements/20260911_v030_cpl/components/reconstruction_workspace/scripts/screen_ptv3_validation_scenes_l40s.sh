#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
PYTHON="${PTV3_PYTHON:-${PROJECT_ROOT}/runtime/ptv3/conda_env/bin/python3.10}"
ZPLUSM_PYTHON="${ZPLUSM_PYTHON:-${PYTHON}}"
VALIDATION_DATA_ROOT="${PTV3_VALIDATION_RGBD_ROOT:-${PROJECT_ROOT}/data/processed_hm3d}"
OUTPUT_ROOT="${PTV3_RECON_ROOT:-${PROJECT_ROOT}/runtime/ptv3/reconstructed_hm3d}"
ALIGNMENT_MANIFEST="${PTV3_ALIGNMENT_MANIFEST:-${PROJECT_ROOT}/runtime/ptv3/alignment_manifest_17train_validation_candidates.json}"
STATUS="${PTV3_VALIDATION_SCREEN_STATUS:-${PROJECT_ROOT}/runtime/ptv3/status/validation_scene_screen.json}"
FRAME_SELECTION="${PTV3_FRAME_SELECTION:-uniform}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/mvsplat${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_HOME="${TORCH_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/torch}"
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/xdg}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/scans_train" "$(dirname "${STATUS}")"
WORK_STATUS="${STATUS}.rows.jsonl"
: > "${WORK_STATUS}"

mapfile -t SCENES < <(
  "${PYTHON}" - "${ALIGNMENT_MANIFEST}" <<'PY'
import json, sys
for scene in json.load(open(sys.argv[1])).get("validation_scene_ids", []):
    print(scene)
PY
)

for scene_id in "${SCENES[@]}"; do
  scene_output="${OUTPUT_ROOT}/scans_train/${scene_id}"
  package="${scene_output}/zplusm_scene_input.npz"
  provenance="${scene_output}/provenance.json"
  alignment="${scene_output}/sim3_alignment.json"
  reference="${scene_output}/fixed_reference.json"
  stage="passed"
  error=""
  echo "scene=${scene_id} stage=start"

  if [[ ! -s "${package}" || ! -s "${provenance}" ]]; then
    if ! env -u LD_LIBRARY_PATH "${ZPLUSM_PYTHON}" \
      scripts/precompute_zplusm_ptv3_hm3d_scene.py \
      --data-root "${VALIDATION_DATA_ROOT}" \
      --split scans_train \
      --scene-id "${scene_id}" \
      --max-frames 8 \
      --frame-selection "${FRAME_SELECTION}" \
      --output-root "${OUTPUT_ROOT}" \
      --alignment-manifest "${ALIGNMENT_MANIFEST}"; then
      stage="precompute_error"
      error="zplusm_precompute_failed"
    fi
  fi

  if [[ "${stage}" == "passed" && ! -s "${alignment}" ]]; then
    if ! "${PYTHON}" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
      --scene-package "${package}" \
      --provenance "${provenance}" \
      --output "${alignment}" \
      --max-rmse-m 0.25; then
      stage="alignment_rejected"
      error="alignment_rmse_exceeds_0.25m"
    fi
  fi

  if [[ "${stage}" == "passed" ]] && ! "${PYTHON}" -c \
    'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("training_alignment_allowed") else 1)' \
    "${alignment}"; then
    stage="alignment_rejected"
    error="alignment_rmse_exceeds_0.25m"
  fi

  if [[ "${stage}" == "passed" ]]; then
    if [[ ! -s "${reference}" ]] || ! "${PYTHON}" -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("meets_minimum_trusted_voxels") else 1)' \
      "${reference}"; then
      if ! "${PYTHON}" scripts/select_ptv3_fixed_reference_camera.py \
        --scene-package "${package}" \
        --alignment "${alignment}" \
        --provenance "${provenance}" \
        --output "${reference}"; then
        stage="reference_rejected"
        error="no_valid_fixed_reference"
      fi
    fi
  fi

  "${PYTHON}" - "${scene_id}" "${stage}" "${error}" "${alignment}" "${reference}" "${WORK_STATUS}" <<'PY'
import json, sys
from pathlib import Path
scene, stage, error, alignment_path, reference_path, output = sys.argv[1:]
row = {"scene_id": scene, "status": stage, "error": error or None}
if Path(alignment_path).is_file():
    alignment = json.load(open(alignment_path))
    row["alignment_rmse_m"] = alignment.get("rmse_m")
if Path(reference_path).is_file():
    reference = json.load(open(reference_path))
    row["trusted_voxels"] = reference.get("trusted_voxels")
    row["grid_size_m"] = reference.get("preprocess_config", {}).get("grid_size_m")
with open(output, "a") as handle:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(json.dumps(row, ensure_ascii=False))
PY
done

"${PYTHON}" - "${ALIGNMENT_MANIFEST}" "${WORK_STATUS}" "${STATUS}" "${FRAME_SELECTION}" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest_path, rows_path, status_path = map(Path, sys.argv[1:4])
frame_selection = sys.argv[4]
rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
payload = {
    "schema": "nav3r-ptv3-validation-scene-screen/v1",
    "status": "complete",
    "alignment_manifest": str(manifest_path),
    "alignment_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "frame_selection": frame_selection,
    "candidate_count": len(rows),
    "passed_count": sum(row["status"] == "passed" for row in rows),
    "rejected_count": sum(row["status"] != "passed" for row in rows),
    "scenes": rows,
    "selection_uses_navigation_labels_or_metrics": False,
    "quality_claim_allowed": False,
}
status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY
