#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
PYTHON="${PTV3_PYTHON:-${PROJECT_ROOT}/runtime/ptv3/conda_env/bin/python3.10}"
ZPLUSM_PYTHON="${ZPLUSM_PYTHON:-${PYTHON}}"
TRAIN_DATA_ROOT="${PTV3_TRAIN_RGBD_ROOT:-${PROJECT_ROOT}/runtime/ptv3/data/processed_hm3d_official_train}"
VALIDATION_DATA_ROOT="${PTV3_VALIDATION_RGBD_ROOT:-${PROJECT_ROOT}/data/processed_hm3d}"
OUTPUT_ROOT="${PTV3_RECON_ROOT:-${PROJECT_ROOT}/runtime/ptv3/reconstructed_hm3d}"
VALIDATION_OUTPUT_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${OUTPUT_ROOT}}"
ALIGNMENT_MANIFEST="${PTV3_ALIGNMENT_MANIFEST:-${PROJECT_ROOT}/runtime/ptv3/alignment_manifest_17train_5val.json}"
STATUS="${PTV3_PRECOMPUTE_STATUS:-${PROJECT_ROOT}/runtime/ptv3/status/expanded_scene_precompute.json}"
VALIDATION_FRAME_SELECTION_REQUIRED="${PTV3_VALIDATION_FRAME_SELECTION_REQUIRED:-}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/mvsplat${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_HOME="${TORCH_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/torch}"
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/xdg}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/scans_train" "$(dirname "${STATUS}")"

mapfile -t SCENE_ROLES < <(
  "${PYTHON}" - "${ALIGNMENT_MANIFEST}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for scene in m["selected_train_scene_ids"]:
    print("train\t" + scene)
for scene in m.get("validation_scene_ids", []):
    print("validation\t" + scene)
PY
)

for entry in "${SCENE_ROLES[@]}"; do
  role="${entry%%$'\t'*}"
  scene_id="${entry#*$'\t'}"
  if [[ "${role}" == "train" ]]; then
    data_root="${TRAIN_DATA_ROOT}"
    output_root="${OUTPUT_ROOT}"
  else
    data_root="${VALIDATION_DATA_ROOT}"
    output_root="${VALIDATION_OUTPUT_ROOT}"
  fi
  scene_output="${output_root}/scans_train/${scene_id}"
  package="${scene_output}/zplusm_scene_input.npz"
  provenance="${scene_output}/provenance.json"
  alignment="${scene_output}/sim3_alignment.json"
  reference="${scene_output}/fixed_reference.json"
  echo "role=${role} scene=${scene_id} stage=start"
  if [[ ! -s "${package}" || ! -s "${provenance}" ]]; then
    env -u LD_LIBRARY_PATH "${ZPLUSM_PYTHON}" \
      scripts/precompute_zplusm_ptv3_hm3d_scene.py \
      --data-root "${data_root}" \
      --split scans_train \
      --scene-id "${scene_id}" \
      --max-frames 8 \
      --output-root "${output_root}" \
      --alignment-manifest "${ALIGNMENT_MANIFEST}"
  fi
  if [[ ! -s "${alignment}" ]]; then
    "${PYTHON}" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
      --scene-package "${package}" \
      --provenance "${provenance}" \
      --output "${alignment}" \
      --max-rmse-m 0.25
  fi
  "${PYTHON}" -c \
    'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("training_alignment_allowed") else 1)' \
    "${alignment}"
  if [[ ! -s "${reference}" ]] || ! "${PYTHON}" -c \
    'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("meets_minimum_trusted_voxels") else 1)' \
    "${reference}"; then
    "${PYTHON}" scripts/select_ptv3_fixed_reference_camera.py \
      --scene-package "${package}" \
      --alignment "${alignment}" \
      --provenance "${provenance}" \
      --output "${reference}"
  fi
  "${PYTHON}" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); print("role=%s scene=%s stage=ready rmse=%s voxels=%s grid=%s" % (sys.argv[2],d["scene_id"],json.load(open(sys.argv[3]))["rmse_m"],d["trusted_voxels"],d["preprocess_config"]["grid_size_m"]))' \
    "${reference}" "${role}" "${alignment}"
done

"${PYTHON}" - "${ALIGNMENT_MANIFEST}" "${OUTPUT_ROOT}" "${VALIDATION_OUTPUT_ROOT}" "${STATUS}" "${VALIDATION_FRAME_SELECTION_REQUIRED}" <<'PY'
import hashlib, json, sys
from pathlib import Path

manifest_path, output_root, validation_output_root, status_path = map(Path, sys.argv[1:5])
validation_frame_selection_required = sys.argv[5]
manifest = json.loads(manifest_path.read_text())
roles = {
    **{scene: "train" for scene in manifest["selected_train_scene_ids"]},
    **{scene: "validation" for scene in manifest.get("validation_scene_ids", [])},
}
scenes = []
for scene_id, role in roles.items():
    role_root = output_root if role == "train" else validation_output_root
    root = role_root / "scans_train" / scene_id
    reference = json.loads((root / "fixed_reference.json").read_text())
    alignment = json.loads((root / "sim3_alignment.json").read_text())
    provenance = json.loads((root / "provenance.json").read_text())
    frame_selection = provenance.get("frame_selection", {}).get("mode", "legacy_unspecified")
    if role == "validation" and validation_frame_selection_required:
        if frame_selection != validation_frame_selection_required:
            raise RuntimeError(
                f"Validation frame-selection mismatch for {scene_id}: "
                f"{frame_selection} != {validation_frame_selection_required}"
            )
    scenes.append({
        "scene_id": scene_id,
        "role": role,
        "alignment_rmse_m": alignment["rmse_m"],
        "trusted_voxels": reference["trusted_voxels"],
        "grid_size_m": reference["preprocess_config"]["grid_size_m"],
        "frame_selection": frame_selection,
        "package_sha256": hashlib.sha256((root / "zplusm_scene_input.npz").read_bytes()).hexdigest(),
    })
payload = {
    "schema": "nav3r-ptv3-expanded-scene-precompute/v1",
    "status": "complete",
    "alignment_manifest": str(manifest_path),
    "train_reconstruction_root": str(output_root / "scans_train"),
    "validation_reconstruction_root": str(validation_output_root / "scans_train"),
    "train_scene_count": sum(s["role"] == "train" for s in scenes),
    "validation_scene_count": sum(s["role"] == "validation" for s in scenes),
    "scenes": scenes,
    "quality_claim_allowed": False,
}
status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY
