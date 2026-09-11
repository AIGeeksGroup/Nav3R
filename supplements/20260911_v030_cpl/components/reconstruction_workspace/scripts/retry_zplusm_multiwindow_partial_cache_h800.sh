#!/usr/bin/env bash
set -euo pipefail

# Repair four resume artifacts where zplusm_scene_input.npz existed but the
# camera-only Sim(3) step had not completed.  Each retry keeps the original
# frozen geometry gate and uses one of at most four GPUs.
ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
TAG="${ZPLUSM_MULTIWINDOW_TAG:-stride4_v2}"
STATUS_ROOT="$ROOT/runtime/ptv3/status"
DATA_ROOT="$ROOT/runtime/ptv3/data/processed_hm3d_official_train"
OUTPUT_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_multiwindow_131072_17train/scans_train"
LOCK="$STATUS_ROOT/zplusm_multiwindow_partial_cache_retry_${TAG}.lock"
STATUS="$STATUS_ROOT/zplusm_multiwindow_partial_cache_retry_${TAG}.json"

cd "$ROOT"
if [[ -s "$STATUS" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "complete")' "$STATUS"; then
  echo "partial_cache_retry_already_complete"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "partial_cache_retry_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

"$PYTHON" - "$STATUS_ROOT/zplusm_multiwindow_22scene_${TAG}.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))["phase"] == "passed"
PY

retry_one() {
  local scene="$1" index="$2" gpu="$3"
  env ZPLUSM_MULTIWINDOW_SCENE_ID="$scene" \
    ZPLUSM_MULTIWINDOW_INDEX="$index" ZPLUSM_MULTIWINDOW_GPU="$gpu" \
    ZPLUSM_MULTIWINDOW_TAG="$TAG" \
    ZPLUSM_MULTIWINDOW_PLAN="$STATUS_ROOT/zplusm_geometry_window_plan_${scene}_${TAG}.json" \
    ZPLUSM_MULTIWINDOW_DATA_ROOT="$DATA_ROOT" \
    bash scripts/run_zplusm_multiwindow_one_h800.sh
}

retry_one TYDavTf8oyy 0 0 & p0=$!
retry_one TYDavTf8oyy 1 1 & p1=$!
retry_one WhNyDTnd9g5 1 2 & p2=$!
retry_one gQgtJ9Stk5s 1 3 & p3=$!
set +e
wait "$p0"; s0=$?
wait "$p1"; s1=$?
wait "$p2"; s2=$?
wait "$p3"; s3=$?
set -e

for scene in TYDavTf8oyy WhNyDTnd9g5 gQgtJ9Stk5s; do
  "$PYTHON" scripts/finalize_zplusm_multiwindow_scene.py \
    --project-root "$ROOT" --scene-id "$scene" --tag "$TAG" \
    --plan "$STATUS_ROOT/zplusm_geometry_window_plan_${scene}_${TAG}.json" \
    --processed-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
    --max-points 131072 \
    --status "$STATUS_ROOT/zplusm_multiwindow_final_${scene}_${TAG}.json"
done

"$PYTHON" - "$STATUS" "$s0" "$s1" "$s2" "$s3" <<'PY'
import json,sys
from pathlib import Path
codes=list(map(int,sys.argv[2:]))
payload={
  "schema":"nav3r-zplusm-multiwindow-partial-cache-retry/v1",
  "status":"complete",
  "retry_exit_codes":codes,
  "failed_retries_retained_as_geometry-gated_exclusions":sum(code != 0 for code in codes),
  "reference_depth_used_for_calibration":False,
  "point_level_registration_used":False,
}
Path(sys.argv[1]).write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
PY
echo "partial_cache_retry_complete"
