#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
stage2="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
sonata="$runtime/ptv3/checkpoints/sonata.pth"
task_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
ranker="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed777_20260818"
gate="$runtime/ptv3/objectnav_v142_seed777_userapproved_v129_fusion_20260818"
output="${OBJECTNAV_V143_OUTPUT:-$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818}"

for file in \
  "$stage2" "$sonata" \
  "$task_root/best_objectnav_task_adapter.pt" \
  "$task_root/training_report.json" \
  "$ranker/best_point_ranker.pt" \
  "$ranker/training_report.json" \
  "$gate/best_v108_gates.pt" \
  "$gate/training_report.json"; do
  test -s "$file"
done

jq -e '
  ((.status == "phase1_ready" and .best_selection.strict_fusion_gate.passed == true) or
   (.status == "fail" and
    .best_selection.strict_fusion_gate.passed == false and
    ([.best_selection.strict_fusion_gate | to_entries[] | select(.key != "passed" and .value != true) | .key] | sort) == ["correct_loss_advantage_ci_low_above_zero_primary_controls", "correct_loss_below_frozen_mtu3d_baseline"])) and
  .ground_only_fusion == true and
  .formal_hm3d_validation_touched == false and
  .formal_navigation_evaluation_eligible == true and
  .full_predeclared_causal_claim_eligible == false and
  .ranker_source_acceptance.mode == "explicit_user_approved_coordinate_specificity_shortfall" and
  .ranker_source_acceptance.coordinate_specificity_user_approved_override == true and
  .point_control_binding_audit.status == "pass" and
  .point_control_binding_audit.gates.passed == true
' "$gate/training_report.json" >/dev/null

mkdir -p "$output"
"$python" "$code/scripts/package_objectnav_v105_deploy.py" \
  --project-root "$code" \
  --point-ranker-checkpoint "$ranker/best_point_ranker.pt" \
  --point-ranker-report "$ranker/training_report.json" \
  --gate-checkpoint "$gate/best_v108_gates.pt" \
  --gate-report "$gate/training_report.json" \
  --shared-task-adapter "$task_root/best_objectnav_task_adapter.pt" \
  --shared-task-report "$task_root/training_report.json" \
  --stage2-checkpoint "$stage2" \
  --sonata-checkpoint "$sonata" \
  --output "$output/adapter_v108.pt" \
  --manifest "$output/deploy_manifest.json" \
  --allow-user-approved-discrete-fusion-loss-shortfall

jq -e '
  .fusion_variant == "v108_calibrated_confidence" and
  .ground_only_fusion == true and
  .formal_navigation_evaluation_eligible == true and
  .full_predeclared_causal_claim_eligible == false and
  .ranker_source_acceptance.coordinate_specificity_user_approved_override == true and
  (.fusion_selection_acceptance.mode == "predeclared_fusion_gate_pass" or
   .fusion_selection_acceptance.mode == "explicit_user_approved_probability_loss_family_shortfall")
' "$output/deploy_manifest.json" >/dev/null
printf 'ObjectNav v143 seed777 user-approved deployment package: PASS\n'
