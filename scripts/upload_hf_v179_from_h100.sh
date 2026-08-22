#!/usr/bin/env bash
set -euo pipefail

# Run only on H100-1 after `hf auth login`.  This script never prints or
# accepts a token argument and never routes model/data artifacts through the
# local Windows machine.

REPO_ID=${NAV3R_HF_REPO_ID:-AIGeeksGroup/Nav3R}
ROOT=${NAV3R_REMOTE_ROOT:-/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814}
OFFLINE="$ROOT/runtime/publication_staging/20260822/global_semantic_v2_b64_noappend_confirmatory4"
V179="$ROOT/runtime/objectnav_hm3d_v2/v179_global_semantic_b64_large66_r2_20260822"
ADAPTER_ROOT="$ROOT/runtime/ptv3/official_ovon_world_v10"
AUDIT_DIR="$ROOT/runtime/publication_staging/20260822/hf_upload_audit"
AUDIT_JSON="$AUDIT_DIR/hf_upload_audit_20260822.json"

OFFLINE_PREFIX=experiments/offline_global_semantic_v2_b64_noappend_confirmatory4
V179_PREFIX=experiments/objectnav_v179_global_semantic_b64_large66

command -v hf >/dev/null
mkdir -p "$AUDIT_DIR"
hf auth whoami > "$AUDIT_DIR/authenticated_account.txt"

test -d "$OFFLINE"
test -d "$V179"
test -f "$OFFLINE/SHA256SUMS.txt"
test -f "$V179/controller/HF_PUBLICATION_SHA256SUMS.txt"

(cd "$OFFLINE" && sha256sum -c SHA256SUMS.txt)
(cd "$V179" && sha256sum -c controller/HF_PUBLICATION_SHA256SUMS.txt)

declare -A ADAPTER_SHA=(
  [42]=8b5900673461ccfdce00413563a983a38da480e1d73979dc33a93aafa96fe707
  [123]=ae602f9747d02f466926df03c0c0b506764c57e2b47d56e0f4ee0b5a52643526
  [777]=886e454edef9a947fa18b426c0197959af79ac62f42e109974e837ad21673e3c
)
for seed in 42 123 777; do
  adapter="$ADAPTER_ROOT/seed${seed}/best_adapter.pt"
  test "$(sha256sum "$adapter" | awk '{print $1}')" = "${ADAPTER_SHA[$seed]}"
done

offline_count=$(wc -l < "$OFFLINE/SHA256SUMS.txt")
v179_count=$(wc -l < "$V179/controller/HF_PUBLICATION_SHA256SUMS.txt")
test "$offline_count" -eq 9
test "$v179_count" -eq 316

hf upload "$REPO_ID" "$OFFLINE" "$OFFLINE_PREFIX" \
  --exclude '*.tmp' \
  --commit-message 'data: publish global-semantic b64 offline evidence'

hf upload "$REPO_ID" "$V179" "$V179_PREFIX/data" \
  --exclude '*.tmp' \
  --commit-message 'data: publish v179 ObjectNav records and videos'

for seed in 42 123 777; do
  hf upload "$REPO_ID" \
    "$ADAPTER_ROOT/seed${seed}/best_adapter.pt" \
    "$V179_PREFIX/adapters/seed${seed}/best_adapter.pt" \
    --commit-message "model: publish v179 seed${seed} frozen adapter"
done

HF_BIN=$(command -v hf)
HF_PYTHON=$(head -1 "$HF_BIN" | sed 's/^#!//')
test -x "$HF_PYTHON"
"$HF_PYTHON" - "$REPO_ID" "$OFFLINE_PREFIX" "$V179_PREFIX" \
  "$offline_count" "$v179_count" "$AUDIT_JSON" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi


repo_id, offline_prefix, v179_prefix, offline_expected, v179_expected, output = sys.argv[1:]
files = HfApi().list_repo_files(repo_id=repo_id, repo_type="model")
offline = sorted(path for path in files if path.startswith(offline_prefix + "/"))
v179_data = sorted(path for path in files if path.startswith(v179_prefix + "/data/"))
adapters = sorted(path for path in files if path.startswith(v179_prefix + "/adapters/"))
expected_adapters = [
    f"{v179_prefix}/adapters/seed42/best_adapter.pt",
    f"{v179_prefix}/adapters/seed123/best_adapter.pt",
    f"{v179_prefix}/adapters/seed777/best_adapter.pt",
]
checks = {
    "offline_file_count_at_least_manifest": len(offline) >= int(offline_expected) + 1,
    "v179_data_file_count_at_least_manifest": len(v179_data) >= int(v179_expected) + 1,
    "three_adapters_present": all(path in adapters for path in expected_adapters),
}
payload = {
    "schema": "nav3r-hf-publication-audit/v1",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "repo_id": repo_id,
    "checks": checks,
    "passed": all(checks.values()),
    "offline_prefix": offline_prefix,
    "offline_files": offline,
    "v179_prefix": v179_prefix,
    "v179_data_files": v179_data,
    "adapter_files": adapters,
    "repo_file_count": len(files),
    "repo_listing_sha256": hashlib.sha256(
        "\n".join(sorted(files)).encode("utf-8")
    ).hexdigest(),
}
Path(output).write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
if not payload["passed"]:
    raise SystemExit(json.dumps(checks, sort_keys=True))
print(json.dumps({"passed": True, "repo_file_count": len(files)}, sort_keys=True))
PY

hf upload "$REPO_ID" "$AUDIT_JSON" \
  "$V179_PREFIX/hf_upload_audit_20260822.json" \
  --commit-message 'docs: add v179 Hugging Face upload audit'

printf 'HF publication complete: repo=%s audit=%s\n' "$REPO_ID" "$AUDIT_JSON"
