#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v103_hierarchical_logit_fusion_seed42_h100.sh"
task_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
ranker="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed777_20260818"
audit="$runtime/audits/candidate_control_binding_v128_label600_20260818.json"
mode="${OBJECTNAV_V145_MODE:-dense_joint}"
case "$mode" in
  dense_joint)
    output="$runtime/ptv3/objectnav_v145_seed777_dense_joint_calibration_20260818"
    steps=1536; interval=96; learning_rate=1e-2; joint=1; aux=0.25
    fusion=v108_calibrated_confidence
    ;;
  all_rows)
    output="$runtime/ptv3/objectnav_v145_seed777_allrows_calibration_20260818"
    steps=6000; interval=504; learning_rate=5e-3; joint=0; aux=0.25
    fusion=v108_calibrated_confidence
    ;;
  predicted_class)
    output="$runtime/ptv3/objectnav_v145_seed777_predictedclass_calibration_20260818"
    steps=6000; interval=504; learning_rate=1e-2; joint=1; aux=0.25
    fusion=v115_predicted_class_calibrated
    ;;
  *) printf 'unsupported v145 mode: %s\n' "$mode" >&2; exit 2 ;;
esac

for file in \
  "$launcher" "$ranker/best_point_ranker.pt" "$ranker/training_report.json" \
  "$task_root/best_objectnav_task_adapter.pt" "$task_root/training_report.json" \
  "$task_root/shared_task_logits.pt" "$audit"; do
  test -s "$file"
done
mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'v145 %s already running as pid %s\n' "$mode" "$(<"$output/pid")"
  exit 0
fi
(
  export OBJECTNAV_V103_RANKER_ROOT="$ranker"
  export OBJECTNAV_V103_OUTPUT="$output"
  export OBJECTNAV_V103_GPU="${OBJECTNAV_V145_GPU:-2}"
  export OBJECTNAV_V103_SEED=777
  export OBJECTNAV_V103_STEPS="${OBJECTNAV_V145_STEPS:-$steps}"
  export OBJECTNAV_V103_SELECTION_INTERVAL="${OBJECTNAV_V145_SELECTION_INTERVAL:-$interval}"
  export OBJECTNAV_V103_GRADIENT_ACCUMULATION_ROWS=8
  export OBJECTNAV_V103_FUSION_VARIANT="$fusion"
  export OBJECTNAV_V103_GROUND_ONLY=1
  export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_LOSS="$joint"
  export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_AUX_WEIGHT="$aux"
  export OBJECTNAV_V103_SHARED_TASK_ROOT="$task_root"
  export OBJECTNAV_V103_POSITIVE_SET_OBJECTIVE=probability_mass
  export OBJECTNAV_V103_LEARNING_RATE="$learning_rate"
  export OBJECTNAV_V103_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL=1
  export OBJECTNAV_V103_ALLOW_USER_APPROVED_COORDINATE_SPECIFICITY_SHORTFALL=1
  export OBJECTNAV_V103_POINT_CONTROL_BINDING_AUDIT="$audit"
  exec bash "$launcher"
) >"$output/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched v145 %s seed777 calibration on GPU %s as pid %s\n' \
  "$mode" "${OBJECTNAV_V145_GPU:-2}" "$pid"
