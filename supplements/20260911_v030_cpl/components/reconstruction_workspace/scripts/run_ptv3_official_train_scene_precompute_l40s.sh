#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
PYTHON="${PTV3_PYTHON:-${PROJECT_ROOT}/runtime/ptv3/conda_env/bin/python3.10}"
ZPLUSM_PYTHON="${ZPLUSM_PYTHON:-${PYTHON}}"
DATA_ROOT="${PTV3_TRAIN_RGBD_ROOT:-${PROJECT_ROOT}/runtime/ptv3/data/processed_hm3d_official_train}"
OUTPUT_ROOT="${PTV3_RECON_ROOT:-${PROJECT_ROOT}/runtime/ptv3/reconstructed_hm3d}"
ALIGNMENT_MANIFEST="${PTV3_ALIGNMENT_MANIFEST:-${PROJECT_ROOT}/runtime/ptv3/alignment_manifest_official_train.json}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/mvsplat${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_HOME="${TORCH_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/torch}"
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_ROOT}/runtime/ptv3/cache/xdg}"

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}/scans_train" "${PROJECT_ROOT}/runtime/ptv3/status"

mapfile -t SCENES < <(
  "${PYTHON}" -c \
    'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["selected_train_scene_ids"]))' \
    "${ALIGNMENT_MANIFEST}"
)

for scene_id in "${SCENES[@]}"; do
  scene_output="${OUTPUT_ROOT}/scans_train/${scene_id}"
  package="${scene_output}/zplusm_scene_input.npz"
  provenance="${scene_output}/provenance.json"
  alignment="${scene_output}/sim3_alignment.json"
  reference="${scene_output}/fixed_reference.json"
  echo "scene=${scene_id} stage=start"
  if [[ ! -s "${package}" || ! -s "${provenance}" ]]; then
    env -u LD_LIBRARY_PATH "${ZPLUSM_PYTHON}" \
      scripts/precompute_zplusm_ptv3_hm3d_scene.py \
      --data-root "${DATA_ROOT}" \
      --split scans_train \
      --scene-id "${scene_id}" \
      --max-frames 8 \
      --output-root "${OUTPUT_ROOT}" \
      --alignment-manifest "${ALIGNMENT_MANIFEST}"
  fi
  if [[ ! -s "${alignment}" ]]; then
    "${PYTHON}" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
      --scene-package "${package}" \
      --provenance "${provenance}" \
      --output "${alignment}" \
      --max-rmse-m 0.25
  fi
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
    'import hashlib,json,sys; p=sys.argv[1]; d=json.load(open(p)); print("scene=%s stage=ready voxels=%s grid=%s reference=%s" % (d["scene_id"],d["trusted_voxels"],d["preprocess_config"]["grid_size_m"],d["selected_camera_index"])); print("reference_sha256="+hashlib.sha256(open(p,"rb").read()).hexdigest())' \
    "${reference}"
done

"${PYTHON}" - "${ALIGNMENT_MANIFEST}" "${OUTPUT_ROOT}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
output_root = Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text())
scenes = []
for scene_id in manifest["selected_train_scene_ids"]:
    root = output_root / "scans_train" / scene_id
    reference = json.loads((root / "fixed_reference.json").read_text())
    alignment = json.loads((root / "sim3_alignment.json").read_text())
    scenes.append(
        {
            "scene_id": scene_id,
            "alignment_rmse_m": alignment["rmse_m"],
            "trusted_voxels": reference["trusted_voxels"],
            "grid_size_m": reference["preprocess_config"]["grid_size_m"],
            "selected_camera_index": reference["selected_camera_index"],
            "package_sha256": hashlib.sha256(
                (root / "zplusm_scene_input.npz").read_bytes()
            ).hexdigest(),
        }
    )
payload = {
    "schema": "nav3r-ptv3-official-train-precompute/v1",
    "status": "complete",
    "alignment_manifest": str(manifest_path),
    "scene_count": len(scenes),
    "scenes": scenes,
    "quality_claim_allowed": False,
}
status = Path("runtime/ptv3/status/official_train_scene_precompute.json")
status.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY
