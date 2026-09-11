#!/usr/bin/env bash
set -euo pipefail

# Resume point used after all model and training-feature payloads have arrived.
SOURCE_HOST="${NAV3R_SOURCE_HOST:-60.171.65.125}"
SOURCE_PORT="${NAV3R_SOURCE_PORT:-30116}"
SOURCE_USER="${NAV3R_SOURCE_USER:-root}"
SOURCE_ROOT="${NAV3R_SOURCE_ROOT:-/root/userdata/Nav3R}"
SOURCE_KEY="${NAV3R_SOURCE_KEY:-${HOME}/.ssh/nav3r_migration_ed25519}"
TARGET_ROOT="${NAV3R_TARGET_ROOT:-/opt/data/gaomingju/Nav3R0805}"
STATE="${TARGET_ROOT}/.codex_automation_state.json"
SSH_TRANSPORT="ssh -i ${SOURCE_KEY} -p ${SOURCE_PORT} -o BatchMode=yes -o StrictHostKeyChecking=no"
SOURCE="${SOURCE_USER}@${SOURCE_HOST}"

pull() {
  local relative="$1" parent
  parent="$(dirname "${relative}")"
  mkdir -p "${TARGET_ROOT}/${parent}"
  rsync -a --partial --info=stats2 -e "${SSH_TRANSPORT}" \
    "${SOURCE}:${SOURCE_ROOT}/${relative}" "${TARGET_ROOT}/${parent}/"
}

python3 - "${STATE}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
path = Path(sys.argv[1])
payload = json.loads(path.read_text()) if path.exists() else {}
payload.update({
    "stage": "migrating_reconstruction_packages",
    "optional_raw_validation_conversion": "excluded_not_consumed_by_frozen_experiment",
    "updated_at": datetime.now(timezone.utc).isoformat(),
})
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY

pull "runtime/ptv3/reconstructed_hm3d/scans_train"
pull "runtime/ptv3/reconstructed_hm3d_geometry_path/scans_train"
pull "runtime/ptv3/alignment_manifest_17train_5val_final.json"
pull "runtime/ptv3/status/expanded_scene_precompute_final.json"
pull "runtime/ptv3/expanded_17x32_5x64/smoke_seed42"

python3 - "${STATE}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
path = Path(sys.argv[1])
payload = json.loads(path.read_text()) if path.exists() else {}
payload.update({
    "stage": "payload_migrated_environment_pending",
    "updated_at": datetime.now(timezone.utc).isoformat(),
})
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY
echo "payload_migration_complete"
