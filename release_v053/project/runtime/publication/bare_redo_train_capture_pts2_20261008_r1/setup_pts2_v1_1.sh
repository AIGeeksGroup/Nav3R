#!/usr/bin/env bash
# PTS2 v1_1 (far filter ON; package_config_v1_1.json, worker v1_1).  Based on setup_pts2_v1.sh.
# PTS2 build (2026-10-08): copy the unchanged inputs from the redo capture (read-only source), verify shas, run setup and
# the two dry-runs (patched runner / worker compiled, no model load).  Usage: bash setup_pts2_v1.sh TAG
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_train_capture_pts2_20261008_r1
OLD=$R/publication/bare_redo_train_capture_20261007_r1
case "$X" in */bare_redo_train_capture_pts2_20261008_r1) ;; *) echo refusing; exit 1;; esac
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
TAG=${1:?tag}
cd "$X"
for f in selection_train600.json expected_fp_train600.json writeoff_control.py; do
  [ -e "$f" ] || cp "$OLD/$f" "$f"
  cmp "$OLD/$f" "$f"
done
sha256sum selection_train600.json expected_fp_train600.json writeoff_control.py
"$PY" run_pts2_capture_v1_1.py setup --arms-json arms_pts2_capture_v1_1.json --caps 10,0,10,10 > "setup_v1_1_${TAG}.log" 2>&1
tail -5 "setup_v1_1_${TAG}.log"
mkdir -p dryrun
export NAV3R_BARE_ARM=cap_pts2
export NAV3R_BARE_ARM_SPEC="$("$PY" -c 'import json;print(json.dumps(json.load(open("package_config_v1_1.json"))["arms"]["cap_pts2"],sort_keys=True))')"
NAV3R_PTS2_MERGE_MAX_DEPTH_M=10.0 NAV3R_PTS2_FAR_FILTER=abs0.10_rel0.05 NAV3R_PTS2_WORKER_DRYRUN="$X/dryrun/patched_worker_v1_1_${TAG}.py" "$PY" pts2_capture_worker_entry_v1_1.py
NAV3R_NAVFIX_AUDIT_PATH=/dev/null NAV3R_DEPTHSPIN_AUDIT_PATH=/dev/null NAV3R_NAVFIX_REQUEST_ROOT=/dev/shm/nav3r_pts2_dryrun NAV3R_BFIX=a+b \
  NAV3R_PTS2_SCHEDULE=every_observation NAV3R_PTS2_MERGE_MAX_DEPTH_M=10.0 NAV3R_DEPTHSPIN_DRYRUN="$X/dryrun/patched_runner_v1_1_${TAG}.py" "$PY" pts2_runner_entry_v1.py
diff "$OLD/patched_runner_dryrun_C0_v2.py" "dryrun/patched_runner_v1_1_${TAG}.py" > "dryrun/runner_vs_redo_v1_1_${TAG}.diff" || true
wc -l "dryrun/runner_vs_redo_v1_1_${TAG}.diff"
find "$OLD" -newermt '-10 minutes' | head -5
echo setup_done
