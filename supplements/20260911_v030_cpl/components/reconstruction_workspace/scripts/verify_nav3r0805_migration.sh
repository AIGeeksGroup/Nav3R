#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
SOURCE_HOST="${NAV3R_SOURCE_HOST:-60.171.65.125}"
SOURCE_PORT="${NAV3R_SOURCE_PORT:-30116}"
SOURCE_USER="${NAV3R_SOURCE_USER:-root}"
SOURCE_ROOT="${NAV3R_SOURCE_ROOT:-/root/userdata/Nav3R}"
SOURCE_KEY="${NAV3R_SOURCE_KEY:-${HOME}/.ssh/nav3r_migration_ed25519}"
STATE="${PROJECT_ROOT}/.codex_automation_state.json"
CHECKSUMS="${PROJECT_ROOT}/MIGRATION_SHA256SUMS.tsv"

files=(
  scripts/train_ptv3_mtu3d_real_ovon_l40s.py
  scripts/run_ptv3_multiscene_experiments_l40s.sh
  nav3r/integration/mtu3d_ptv3_bridge.py
  nav3r/integration/ptv3_token_encoder.py
  nav3r/integration/sonata_bridge.py
  runtime/ptv3/alignment_manifest_17train_5val_final.json
  runtime/ptv3/status/expanded_scene_precompute_final.json
  runtime/ptv3/checkpoints/sonata.pth
  Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin
  20260723/model/model.safetensors
  20260723/dependencies/mvsplat/re10k.ckpt
)

: > "${CHECKSUMS}"
for relative in "${files[@]}"; do
  target="${PROJECT_ROOT}/${relative}"
  [[ -s "${target}" ]] || { echo "missing:${relative}"; exit 2; }
  source_sha="$(ssh -i "${SOURCE_KEY}" -p "${SOURCE_PORT}" -o BatchMode=yes \
    -o StrictHostKeyChecking=no "${SOURCE_USER}@${SOURCE_HOST}" \
    "sha256sum '${SOURCE_ROOT}/${relative}'" | awk '{print $1}')"
  target_sha="$(sha256sum "${target}" | awk '{print $1}')"
  [[ "${source_sha}" == "${target_sha}" ]] || {
    echo "checksum_mismatch:${relative}"
    exit 3
  }
  printf '%s\t%s\n' "${target_sha}" "${relative}" >> "${CHECKSUMS}"
done

python3 - "${PROJECT_ROOT}" "${STATE}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

root, state = map(Path, sys.argv[1:])
manifest = json.loads((root / "runtime/ptv3/alignment_manifest_17train_5val_final.json").read_text())
status = json.loads((root / "runtime/ptv3/status/expanded_scene_precompute_final.json").read_text())
assert manifest["leakage_check_passed"]
assert len(manifest["selected_train_scene_ids"]) == 17
assert len(manifest["validation_scene_ids"]) == 5
assert not set(manifest["selected_train_scene_ids"]) & set(manifest["validation_scene_ids"])
assert status["status"] == "complete"
assert status["train_scene_count"] == 17
assert status["validation_scene_count"] == 5
assert all(x["alignment_rmse_m"] <= 0.25 for x in status["scenes"])
payload = json.loads(state.read_text()) if state.exists() else {}
payload.update({
    "stage": "payload_verified",
    "core_checksums_verified": 11,
    "manifest_sha256": "c4c978893fb3e717872d71ccb2edf1e16fda376325a46a7632882bca282362b4",
    "precompute_status_sha256": "f24c72b4ab35425a4a9aec3f4fd09b2f79d4cc9db29426de3fd88948728b243c",
    "updated_at": datetime.now(timezone.utc).isoformat(),
})
state.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY

echo "migration_payload_verified"
