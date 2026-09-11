#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v103_hierarchical_logit_fusion_seed42_h100.sh"
task_root="${OBJECTNAV_V120_SHARED_TASK_ROOT:?set OBJECTNAV_V120_SHARED_TASK_ROOT to the selected v119/v123 phase1_ready directory}"
allow_shared_task_ground_shortfall="${OBJECTNAV_V120_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL:-0}"

for file in \
  "$launcher" \
  "$task_root/best_objectnav_task_adapter.pt" \
  "$task_root/training_report.json" \
  "$task_root/shared_task_logits.pt"; do
  test -s "$file"
done
if [[ "$allow_shared_task_ground_shortfall" == "1" ]]; then
  jq -e '
    .status == "fail" and
    .selection.gate.passed == false and
    .selection.task.ground_accuracy >= 0.33 and
    ([.selection.gate | to_entries[] | select(.key != "passed" and .value != true) | .key] == ["absolute_ground_at_least_35pct"]) and
    .task_adapter_uses_points == false and
    .task_adapter_uses_goal_coordinates == false
  ' "$task_root/training_report.json" >/dev/null
else
  jq -e '.status == "phase1_ready" and .selection.gate.passed == true and .task_adapter_uses_points == false and .task_adapter_uses_goal_coordinates == false' \
    "$task_root/training_report.json" >/dev/null
fi

launch_seed() {
  local seed="$1"
  local gpu="$2"
  local ranker="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  if [[ "$seed" == "777" ]]; then
    ranker="${OBJECTNAV_V120_SEED777_RANKER_ROOT:-$runtime/ptv3/objectnav_v110r_accum8_v107_lr3e4_type3_seed777_gpu7_20260817}"
  fi
  local output="$runtime/ptv3/objectnav_v120_sharedtask_groundonly_from_v110_seed${seed}_20260818"
  test -s "$ranker/best_point_ranker.pt"
  test -s "$ranker/training_report.json"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'seed %s shared-task fusion already running as pid %s\n' \
      "$seed" "$(<"$output/pid")"
    return
  fi
  (
    export OBJECTNAV_V103_RANKER_ROOT="$ranker"
    export OBJECTNAV_V103_OUTPUT="$output"
    export OBJECTNAV_V103_GPU="$gpu"
    export OBJECTNAV_V103_SEED="$seed"
    export OBJECTNAV_V103_STEPS="${OBJECTNAV_V120_STEPS:-6000}"
    export OBJECTNAV_V103_SELECTION_INTERVAL="${OBJECTNAV_V120_SELECTION_INTERVAL:-1000}"
    export OBJECTNAV_V103_GRADIENT_ACCUMULATION_ROWS=8
    export OBJECTNAV_V103_FUSION_VARIANT=v108_calibrated_confidence
    export OBJECTNAV_V103_GROUND_ONLY=1
    export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_LOSS=1
    export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_AUX_WEIGHT=0.25
    export OBJECTNAV_V103_SHARED_TASK_ROOT="$task_root"
    export OBJECTNAV_V103_POSITIVE_SET_OBJECTIVE=probability_mass
    export OBJECTNAV_V103_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL="$allow_shared_task_ground_shortfall"
    exec bash "$launcher"
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched seed %s shared-task ground-only fusion on GPU %s as pid %s\n' \
    "$seed" "$gpu" "$pid"
}

requested_seeds="${OBJECTNAV_V120_SEEDS:-42 123 777}"
for seed in $requested_seeds; do
  case "$seed" in
    42) launch_seed 42 "${OBJECTNAV_V120_GPU42:-2}" ;;
    123) launch_seed 123 "${OBJECTNAV_V120_GPU123:-4}" ;;
    777) launch_seed 777 "${OBJECTNAV_V120_GPU777:-6}" ;;
    *) printf 'unsupported v120 seed: %s\n' "$seed" >&2; exit 2 ;;
  esac
done
