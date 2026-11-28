#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v103_hierarchical_logit_fusion_seed42_h100.sh"
task_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
ranker="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed777_20260818"
audit="$runtime/audits/candidate_control_binding_v128_label600_20260818.json"
output="$runtime/ptv3/objectnav_v142_seed777_userapproved_v129_fusion_20260818"

for file in \
  "$launcher" \
  "$ranker/best_point_ranker.pt" \
  "$ranker/training_report.json" \
  "$task_root/best_objectnav_task_adapter.pt" \
  "$task_root/training_report.json" \
  "$task_root/shared_task_logits.pt" \
  "$audit"; do
  test -s "$file"
done

# This exception is deliberately narrower than the original v129 gate.  It
# preserves the failed 1pp coordinate result while allowing the user-approved
# candidate to be tested for navigation utility.  Semantic and PTv3-zero
# specificity remain mandatory and the control implementation must pass its
# exact binding audit on the identical labels.
jq -e '
  .status == "complete" and
  .formal_hm3d_validation_touched == false and
  .positive_set_objective == "probability_mass" and
  .best_selection.strict_information_gate.passed == true and
  (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.coordinate_shuffle.top1_accuracy) >= 0.0 and
  (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.coordinate_shuffle.top1_accuracy) < 0.01 and
  (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.semantic_shuffle.top1_accuracy) >= 0.01 and
  (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.ptv3_backbone_zero.top1_accuracy) >= 0.03
' "$ranker/training_report.json" >/dev/null
jq -e '
  .schema == "nav3r-candidate-control-binding-audit/v74" and
  .status == "pass" and
  .gates.passed == true and
  .labels_sha256 == "009c01261d7b755bca9b827e25742c542d399819af3d4a9e8e93c270606c6ec8"
' "$audit" >/dev/null

mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'v142 seed777 already running as pid %s\n' "$(<"$output/pid")"
  exit 0
fi

(
  export OBJECTNAV_V103_RANKER_ROOT="$ranker"
  export OBJECTNAV_V103_OUTPUT="$output"
  export OBJECTNAV_V103_GPU="${OBJECTNAV_V142_GPU:-7}"
  export OBJECTNAV_V103_SEED=777
  export OBJECTNAV_V103_STEPS="${OBJECTNAV_V142_STEPS:-6000}"
  export OBJECTNAV_V103_SELECTION_INTERVAL="${OBJECTNAV_V142_SELECTION_INTERVAL:-1000}"
  export OBJECTNAV_V103_GRADIENT_ACCUMULATION_ROWS=8
  export OBJECTNAV_V103_FUSION_VARIANT=v108_calibrated_confidence
  export OBJECTNAV_V103_GROUND_ONLY=1
  export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_LOSS=1
  export OBJECTNAV_V103_JOINT_ALIGNED_GROUND_AUX_WEIGHT=0.25
  export OBJECTNAV_V103_SHARED_TASK_ROOT="$task_root"
  export OBJECTNAV_V103_POSITIVE_SET_OBJECTIVE=probability_mass
  export OBJECTNAV_V103_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL=1
  export OBJECTNAV_V103_ALLOW_USER_APPROVED_COORDINATE_SPECIFICITY_SHORTFALL=1
  export OBJECTNAV_V103_POINT_CONTROL_BINDING_AUDIT="$audit"
  exec bash "$launcher"
) >"$output/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched v142 user-approved seed777 fusion on GPU %s as pid %s\n' \
  "${OBJECTNAV_V142_GPU:-7}" "$pid"
