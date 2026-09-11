#!/usr/bin/env bash
set -euo pipefail

# Run this script on the selected H800 node. It pulls only the files required
# to reproduce the current reconstruction -> Sonata/PTv3 -> MTU3D experiment.
# Historical experiments, logs, caches, duplicate archives, and unrelated
# checkpoints are intentionally excluded.

SOURCE_HOST="${NAV3R_SOURCE_HOST:-60.171.65.125}"
SOURCE_PORT="${NAV3R_SOURCE_PORT:-30116}"
SOURCE_USER="${NAV3R_SOURCE_USER:-root}"
SOURCE_ROOT="${NAV3R_SOURCE_ROOT:-/root/userdata/Nav3R}"
SOURCE_KEY="${NAV3R_SOURCE_KEY:-${HOME}/.ssh/nav3r_migration_ed25519}"
TARGET_ROOT="${NAV3R_TARGET_ROOT:-/opt/data/gaomingju/Nav3R0805}"
STATE="${TARGET_ROOT}/.codex_automation_state.json"

SSH_TRANSPORT="ssh -i ${SOURCE_KEY} -p ${SOURCE_PORT} -o BatchMode=yes -o StrictHostKeyChecking=no"
SOURCE="${SOURCE_USER}@${SOURCE_HOST}"

mkdir -p "${TARGET_ROOT}"
if find "${TARGET_ROOT}" -mindepth 1 -maxdepth 1 ! -name '.codex_automation_state.json' -print -quit | grep -q .; then
  echo "target_not_empty_resume_safe"
fi

write_state() {
  local stage="$1"
  python3 - "${STATE}" "${stage}" <<'PY'
import json, os, socket, sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
payload = {}
if path.exists():
    payload = json.loads(path.read_text(encoding="utf-8"))
payload.update({
    "stage": sys.argv[2],
    "host": socket.gethostname(),
    "target_root": str(path.parent),
    "migration_pid": os.getppid(),
    "updated_at": datetime.now(timezone.utc).isoformat(),
})
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

pull() {
  local relative="$1"
  local parent
  parent="$(dirname "${relative}")"
  mkdir -p "${TARGET_ROOT}/${parent}"
  rsync -a --partial --info=stats2 -e "${SSH_TRANSPORT}" \
    "${SOURCE}:${SOURCE_ROOT}/${relative}" "${TARGET_ROOT}/${parent}/"
}

write_state "migrating_code"
for item in \
  README.md setup.py requirements.txt .project-root .gitignore demo_nav3r.py app.py \
  configs eval examples assets mvsplat stream3r scripts reports; do
  pull "${item}"
done

mkdir -p "${TARGET_ROOT}/nav3r"
rsync -a --partial --info=stats2 \
  --exclude='visualization/' --exclude='__pycache__/' --exclude='*.pyc' \
  -e "${SSH_TRANSPORT}" "${SOURCE}:${SOURCE_ROOT}/nav3r/" "${TARGET_ROOT}/nav3r/"

# Keep the earlier navigation integrations available without their redundant
# model caches; the current PTv3 experiment consumes the MTU3D checkpoint.
pull "CorrectNav/source"
pull "CorrectNav/deploy"
pull "Nav-R1/source"
pull "Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin"

write_state "migrating_models"
pull "20260723/README.md"
pull "20260723/SHA256SUMS"
pull "20260723/configs"
pull "20260723/scripts"
pull "20260723/dependencies"
pull "20260723/model/model.safetensors"
pull "runtime/ptv3/MTU3D-src"
pull "runtime/ptv3/PointTransformerV3"
pull "runtime/ptv3/sonata"
pull "runtime/ptv3/checkpoints/sonata.pth"
pull "runtime/ptv3/checkpoints/mtu3d"
pull "runtime/ptv3/tokenizers"

write_state "migrating_training_data"
pull "runtime/ptv3/data/3dvlm_hm3d_subset"
pull "runtime/ptv3/data/extracted/embodied_scan_stage2_feat/HM3D"
pull "runtime/ptv3/data/extracted/embodied_scan_vle_data/ovon"
pull "runtime/ptv3/data/processed_hm3d_official_train"
# The 3.4GB raw validation conversion is not consumed by the frozen formal
# experiment. Its validated reconstruction packages are migrated below. On
# the destination Ceph filesystem this optional tree also caused pathological
# metadata stalls, so it is intentionally excluded from the reproducible set.
pull "runtime/ptv3/reconstructed_hm3d/scans_train"
pull "runtime/ptv3/reconstructed_hm3d_geometry_path/scans_train"

write_state "migrating_frozen_state"
pull "runtime/ptv3/alignment_manifest_17train_5val_final.json"
pull "runtime/ptv3/status/expanded_scene_precompute_final.json"
pull "runtime/ptv3/expanded_17x32_5x64/smoke_seed42"

write_state "payload_migrated_environment_pending"
echo "payload_migration_complete"
