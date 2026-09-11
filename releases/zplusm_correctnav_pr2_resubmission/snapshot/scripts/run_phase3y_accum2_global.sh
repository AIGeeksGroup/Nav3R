#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "${SCRIPT_DIR}")" == "immutable" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "${REPO_ROOT}"
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${1:-42}"
if [[ "${SEED}" != "42" ]]; then
  echo "Phase3y begins with the frozen seed42 pilot only." >&2
  exit 1
fi
PHASE3X_REPORT="${PHASE3Y_PHASE3X_REPORT:-reports/phase3x_step50_multiseed.json}"
CORE_MANIFEST="${PHASE3Y_CORE_HASH_MANIFEST:-reports/provenance/phase3y_accum2_core.sha256}"
VARIANT="phase3y_accum2_ratio_preserved_global"
TRAIN_BATCHES=1000
ACCUMULATE=2
EXPECTED_UPDATES=500
CHECKPOINT_INTERVAL=50
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${TRAIN_BATCHES}"
STATE_ROOT="experiments/recon_phase3_20260721"
STATUS_FILE="${STATE_ROOT}/${VARIANT}_seed${SEED}.status"
LOCK="${STATE_ROOT}/${VARIANT}_seed${SEED}.lock"
SELECTION="reports/${RUN_NAME}_checkpoint_selection.json"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3y seed42 pilot is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${PHASE3X_REPORT}" "${CORE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3y prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
for required_manifest_path in \
  "${BASH_SOURCE[0]}" \
  "${PHASE3X_REPORT}" \
  nav3r/training_controls.py \
  nav3r/confidence.py \
  stream3r/models/components/aggregator/streamaggregator.py \
  nav3r/eval/in_domain.py \
  stream3r/models/stream3r.py \
  stream3r/models/multiview_dust3r_module.py \
  configs/experiment/nav3r/nav3r.yaml \
  scripts/run_phase3_optimization.sh \
  scripts/run_phase3n_deterministic_checkpoint_pilot.sh \
  scripts/select_phase3_candidate.py; do
  if ! awk -v target="${required_manifest_path}" \
    '$2 == target { found=1 } END { exit !found }' "${CORE_MANIFEST}"; then
    echo "Phase3y core manifest omits ${required_manifest_path}" >&2
    exit 1
  fi
done
.venv/bin/python - "${PHASE3X_REPORT}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("all_seeds_eligible") is not False:
    raise SystemExit("Phase3y requires a completed rejected Phase3x report")
if int(payload.get("seed_count", 0)) != 3:
    raise SystemExit("Phase3x report is not a complete three-seed result")
if set(map(str, payload.get("required_seeds", []))) != {"42", "123", "777"}:
    raise SystemExit("Phase3x report does not enforce seeds 42/123/777")
if payload.get("test_set_used_for_selection") is not False:
    raise SystemExit("Phase3x report does not prove official-test isolation")
records = {str(item.get("name")): item for item in payload.get("seeds", [])}
if set(records) != {"42", "123", "777"}:
    raise SystemExit("Phase3x report lacks all three seed records")
if records["123"].get("eligible") is not False:
    raise SystemExit("Phase3x seed123 is not recorded as rejected")
PY

printf 'running pid=%s seed=%s train_batches=%s accumulation=%s expected_updates=%s\n' \
  "$$" "${SEED}" "${TRAIN_BATCHES}" "${ACCUMULATE}" "${EXPECTED_UPDATES}" \
  > "${STATUS_FILE}"
set +e
PHASE3N_SEED="${SEED}" \
PHASE3N_STEPS="${TRAIN_BATCHES}" \
PHASE3N_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}" \
PHASE3N_VARIANT="${VARIANT}" \
PHASE3N_COVERAGE_WEIGHT=0.10 \
PHASE3N_COVERAGE_NORMALIZATION=origin_scale \
PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0 \
PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
PHASE3N_SURFACE_NORMAL_WEIGHT=0.05 \
PHASE3N_ANTI_FORGETTING_WEIGHT=500.0 \
PHASE3N_LEARNING_RATE=5e-6 \
PHASE3N_FREEZE_MODE=hint_camera_depth_no_local \
PHASE3N_REQUIRE_METRIC_ANCHORED=true \
PHASE3_ANTI_FORGETTING_MODE=relative_rms \
PHASE3_ANTI_FORGETTING_SCALE_FLOOR=1e-3 \
PHASE3_CAMERA_LR_MULTIPLIER=0.30 \
PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
PHASE3_SCHEDULER_WARMUP_START_LR=5e-7 \
PHASE3_SCHEDULER_ETA_MIN=5e-7 \
PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
PHASE3_ACCUMULATE_GRAD_BATCHES="${ACCUMULATE}" \
PHASE3_DETERMINISTIC=true \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
runner_status=$?
set -e
if [[ "${runner_status}" -ne 0 && "${runner_status}" -ne 2 ]]; then
  exit "${runner_status}"
fi

.venv/bin/python - \
  "logs/phase3_train/runs/${RUN_NAME}/.hydra/config.yaml" \
  "logs/phase3_train/runs/${RUN_NAME}/checkpoints" \
  "${TRAIN_BATCHES}" "${ACCUMULATE}" "${EXPECTED_UPDATES}" \
  "${CHECKPOINT_INTERVAL}" <<'PY'
import re
import sys
from pathlib import Path

import yaml

config_path, checkpoint_dir = map(Path, sys.argv[1:3])
train_batches, accumulation, expected_updates, checkpoint_interval = map(
    int, sys.argv[3:7]
)
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
checks = {
    "trainer.limit_train_batches": (
        int(config["trainer"]["limit_train_batches"]), train_batches
    ),
    "trainer.accumulate_grad_batches": (
        int(config["trainer"]["accumulate_grad_batches"]), accumulation
    ),
    "model.scheduler_preserve_group_ratios": (
        bool(config["model"]["scheduler_preserve_group_ratios"]), True
    ),
    "model.net.freeze": (
        config["model"]["net"]["freeze"], "hint_camera_depth_no_local"
    ),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(f"Phase3y config mismatch {name}: {actual!r} != {expected!r}")
steps = []
for path in checkpoint_dir.glob("*.ckpt"):
    match = re.search(r"[-=](\d+)\.ckpt$", path.name)
    if match:
        steps.append(int(match.group(1)))
expected_grid = set(range(checkpoint_interval, expected_updates + 1, checkpoint_interval))
if set(steps) != expected_grid:
    raise SystemExit(
        "Phase3y checkpoint grid is incomplete: "
        f"expected={sorted(expected_grid)}, got={sorted(steps)}"
    )
PY

if [[ ! -f "${SELECTION}" ]]; then
  echo "Phase3y selection report is missing: ${SELECTION}" >&2
  exit 1
fi
if [[ "${runner_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
else
  FINAL_STATE="complete_no_candidate"
fi
printf '%s runner_status=%s train_batches=%s accumulation=%s optimizer_updates=%s report=%s\n' \
  "${FINAL_STATE}" "${runner_status}" "${TRAIN_BATCHES}" "${ACCUMULATE}" \
  "${EXPECTED_UPDATES}" "${SELECTION}" > "${STATUS_FILE}"
echo "PHASE3Y_ACCUM2_GLOBAL_COMPLETE runner_status=${runner_status}"
exit "${runner_status}"
