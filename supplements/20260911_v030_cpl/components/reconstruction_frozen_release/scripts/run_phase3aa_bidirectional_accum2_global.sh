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
[[ "${SEED}" == "42" ]] || { echo "Phase3aa begins with the frozen seed42 pilot only." >&2; exit 1; }
PHASE3Y_REPORT="${PHASE3AA_PHASE3Y_REPORT:-reports/phase3_phase3y_accum2_ratio_preserved_global_seed42_n1000_checkpoint_selection.json}"
PHASE3Z_REPORT="${PHASE3AA_PHASE3Z_REPORT:-reports/phase3_phase3z_normal075_accum2_global_seed42_n1000_checkpoint_selection.json}"
DIAGNOSIS="${PHASE3AA_DIAGNOSIS:-reports/phase3z_normal_objective_alignment_diagnosis.json}"
CORE_MANIFEST="${PHASE3AA_CORE_HASH_MANIFEST:-reports/provenance/phase3aa_bidirectional_core.sha256}"
VARIANT="phase3aa_bidirectional_accum2_global"
TRAIN_BATCHES=1000
ACCUMULATE=2
EXPECTED_UPDATES=500
CHECKPOINT_INTERVAL=50
COVERAGE_DIRECTION=bidirectional
SURFACE_NORMAL_WEIGHT=0.05
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${TRAIN_BATCHES}"
STATE_ROOT="experiments/recon_phase3_20260721"
STATUS_FILE="${STATE_ROOT}/${VARIANT}_seed${SEED}.status"
LOCK="${STATE_ROOT}/${VARIANT}_seed${SEED}.lock"
SELECTION="reports/${RUN_NAME}_checkpoint_selection.json"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3aa seed42 pilot is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == failed ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${PHASE3Y_REPORT}" "${PHASE3Z_REPORT}" "${DIAGNOSIS}" "${CORE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3aa prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
for required_manifest_path in \
  "${BASH_SOURCE[0]}" \
  "${PHASE3Y_REPORT}" \
  "${PHASE3Z_REPORT}" \
  "${DIAGNOSIS}" \
  nav3r/training_controls.py \
  nav3r/confidence.py \
  nav3r/consistency.py \
  stream3r/models/components/aggregator/streamaggregator.py \
  nav3r/eval/in_domain.py \
  stream3r/models/stream3r.py \
  stream3r/models/multiview_dust3r_module.py \
  configs/experiment/nav3r/nav3r.yaml \
  scripts/run_phase3_optimization.sh \
  scripts/run_phase3n_deterministic_checkpoint_pilot.sh \
  scripts/select_phase3_candidate.py; do
  awk -v target="${required_manifest_path}" \
    '$2 == target { found=1 } END { exit !found }' "${CORE_MANIFEST}" || {
      echo "Phase3aa core manifest omits ${required_manifest_path}" >&2
      exit 1
    }
done

.venv/bin/python - "${PHASE3Y_REPORT}" "${PHASE3Z_REPORT}" "${DIAGNOSIS}" <<'PY'
import json
import sys

y_report, z_report, diagnosis = [json.load(open(path, encoding="utf-8")) for path in sys.argv[1:]]
expected = {f"step{step}" for step in range(50, 501, 50)}
for label, report in (("Phase3y", y_report), ("Phase3z", z_report)):
    records = {str(item.get("name")): item for item in report.get("candidates", [])}
    if report.get("selected") is not None:
        raise SystemExit(f"{label} unexpectedly selected a candidate")
    if set(records) != expected or any(item.get("eligible") for item in records.values()):
        raise SystemExit(f"{label} does not contain the complete rejected checkpoint grid")
    policy = report.get("policy") or {}
    if policy.get("test_set_used_for_selection") is not False:
        raise SystemExit(f"{label} does not prove official-test isolation")
    if policy.get("require_metric_anchored") is not True:
        raise SystemExit(f"{label} did not enforce metric-anchored geometry")
comparison = diagnosis.get("comparison") or {}
if diagnosis.get("status") != "complete":
    raise SystemExit("Phase3z alignment diagnosis is incomplete")
if diagnosis.get("conclusion") != "scalar_normal_weight_trades_away_raw_accuracy_without_gate_pass":
    raise SystemExit("Phase3z evidence does not authorize the bidirectional coverage intervention")
if comparison.get("matched_checkpoint_steps") != list(range(50, 501, 50)):
    raise SystemExit("Phase3z alignment diagnosis does not cover the fixed checkpoint grid")
if abs(float(comparison.get("reference_surface_normal_weight", -1)) - 0.05) > 1e-12:
    raise SystemExit("Phase3aa reference normal weight must be 0.05")
if abs(float(comparison.get("changed_surface_normal_weight", -1)) - 0.075) > 1e-12:
    raise SystemExit("Phase3aa changed normal weight must be 0.075")
if diagnosis.get("official_test_set_used") is not False:
    raise SystemExit("Phase3z diagnosis does not prove official-test isolation")
PY

printf 'running pid=%s seed=%s train_batches=%s accumulation=%s expected_updates=%s coverage_direction=%s surface_normal_weight=%s\n' \
  "$$" "${SEED}" "${TRAIN_BATCHES}" "${ACCUMULATE}" "${EXPECTED_UPDATES}" \
  "${COVERAGE_DIRECTION}" "${SURFACE_NORMAL_WEIGHT}" > "${STATUS_FILE}"
set +e
PHASE3N_SEED="${SEED}" \
PHASE3N_STEPS="${TRAIN_BATCHES}" \
PHASE3N_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}" \
PHASE3N_VARIANT="${VARIANT}" \
PHASE3N_COVERAGE_WEIGHT=0.10 \
PHASE3N_COVERAGE_NORMALIZATION=origin_scale \
PHASE3N_COVERAGE_DIRECTION="${COVERAGE_DIRECTION}" \
PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0 \
PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
PHASE3N_SURFACE_NORMAL_WEIGHT="${SURFACE_NORMAL_WEIGHT}" \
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
  "${CHECKPOINT_INTERVAL}" "${COVERAGE_DIRECTION}" "${SURFACE_NORMAL_WEIGHT}" <<'PY'
import re
import sys
from pathlib import Path

import yaml

config_path, checkpoint_dir = map(Path, sys.argv[1:3])
train_batches, accumulation, expected_updates, checkpoint_interval = map(int, sys.argv[3:7])
coverage_direction = sys.argv[7]
surface_normal_weight = float(sys.argv[8])
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
checks = {
    "trainer.limit_train_batches": (int(config["trainer"]["limit_train_batches"]), train_batches),
    "trainer.accumulate_grad_batches": (int(config["trainer"]["accumulate_grad_batches"]), accumulation),
    "model.scheduler_preserve_group_ratios": (bool(config["model"]["scheduler_preserve_group_ratios"]), True),
    "model.net.freeze": (config["model"]["net"]["freeze"], "hint_camera_depth_no_local"),
    "model.nav3r_point_coverage_weight": (float(config["model"]["nav3r_point_coverage_weight"]), 0.10),
    "model.nav3r_point_coverage_normalization": (config["model"]["nav3r_point_coverage_normalization"], "origin_scale"),
    "model.nav3r_point_coverage_direction": (config["model"]["nav3r_point_coverage_direction"], coverage_direction),
    "model.nav3r_pose_global_scale_loss_weight": (float(config["model"]["nav3r_pose_global_scale_loss_weight"]), 0.50),
    "model.nav3r_depth_global_scale_weight": (float(config["model"]["nav3r_depth_global_scale_weight"]), 0.10),
    "model.nav3r_surface_normal_weight": (float(config["model"]["nav3r_surface_normal_weight"]), surface_normal_weight),
}
for name, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(f"Phase3aa config mismatch {name}: {actual!r} != {expected!r}")
steps = []
for path in checkpoint_dir.glob("*.ckpt"):
    match = re.search(r"[-=](\d+)\.ckpt$", path.name)
    if match:
        steps.append(int(match.group(1)))
expected_grid = set(range(checkpoint_interval, expected_updates + 1, checkpoint_interval))
if set(steps) != expected_grid:
    raise SystemExit(f"Phase3aa checkpoint grid is incomplete: expected={sorted(expected_grid)}, got={sorted(steps)}")
PY

[[ -f "${SELECTION}" ]] || { echo "Phase3aa selection report is missing: ${SELECTION}" >&2; exit 1; }
if [[ "${runner_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
else
  FINAL_STATE=complete_no_candidate
fi
printf '%s runner_status=%s train_batches=%s accumulation=%s optimizer_updates=%s coverage_direction=%s surface_normal_weight=%s report=%s\n' \
  "${FINAL_STATE}" "${runner_status}" "${TRAIN_BATCHES}" "${ACCUMULATE}" \
  "${EXPECTED_UPDATES}" "${COVERAGE_DIRECTION}" "${SURFACE_NORMAL_WEIGHT}" "${SELECTION}" > "${STATUS_FILE}"
echo "PHASE3AA_BIDIRECTIONAL_ACCUM2_GLOBAL_COMPLETE runner_status=${runner_status}"
exit "${runner_status}"
