#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
stage2="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
sonata="$runtime/ptv3/checkpoints/sonata.pth"
task_root="${OBJECTNAV_V124_SHARED_TASK_ROOT:?set OBJECTNAV_V124_SHARED_TASK_ROOT to the selected point-free phase1_ready directory}"
output="${OBJECTNAV_V124_OUTPUT:-$runtime/ptv3/objectnav_v124_sharedtask_deploy_three_seed_20260818}"

for file in \
  "$stage2" "$sonata" \
  "$task_root/best_objectnav_task_adapter.pt" \
  "$task_root/training_report.json"; do
  test -s "$file"
done
jq -e '.status == "phase1_ready" and .selection.gate.passed == true and .formal_hm3d_validation_touched == false and .task_adapter_uses_points == false and .task_adapter_uses_goal_coordinates == false' \
  "$task_root/training_report.json" >/dev/null
mkdir -p "$output"

package_seed() {
  local seed="$1"
  local ranker="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  if [[ "$seed" == "777" ]]; then
    ranker="${OBJECTNAV_V124_SEED777_RANKER_ROOT:-$runtime/ptv3/objectnav_v110r_accum8_v107_lr3e4_type3_seed777_gpu7_20260817}"
  fi
  local gate_variable="OBJECTNAV_V124_GATE_ROOT_${seed}"
  local default_gate="$runtime/ptv3/objectnav_v120_sharedtask_groundonly_from_v110_seed${seed}_20260818"
  local gate="${!gate_variable:-$default_gate}"
  local destination="$output/seed${seed}"
  mkdir -p "$destination"
  for file in \
    "$ranker/best_point_ranker.pt" \
    "$ranker/training_report.json" \
    "$gate/best_v108_gates.pt" \
    "$gate/training_report.json"; do
    test -s "$file"
  done
  jq -e '.status == "phase1_ready" and .best_selection.strict_fusion_gate.passed == true and .ground_only_fusion == true and .formal_hm3d_validation_touched == false' \
    "$gate/training_report.json" >/dev/null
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
    --output "$destination/adapter_v108.pt" \
    --manifest "$destination/manifest.json"
}

for seed in 42 123 777; do package_seed "$seed"; done

jq -e -n \
  --slurpfile m42 "$output/seed42/manifest.json" \
  --slurpfile m123 "$output/seed123/manifest.json" \
  --slurpfile m777 "$output/seed777/manifest.json" \
  '($m42[0].shared_task_adapter_sha256 == $m123[0].shared_task_adapter_sha256) and
   ($m42[0].shared_task_adapter_sha256 == $m777[0].shared_task_adapter_sha256) and
   ($m42[0].ground_only_fusion == true) and
   ($m123[0].ground_only_fusion == true) and
   ($m777[0].ground_only_fusion == true)' >/dev/null

jq -n \
  --slurpfile m42 "$output/seed42/manifest.json" \
  --slurpfile m123 "$output/seed123/manifest.json" \
  --slurpfile m777 "$output/seed777/manifest.json" \
  '{
    schema: "nav3r-objectnav-v124-sharedtask-three-seed-deploy-manifest/v1",
    status: "pass",
    fusion_variant: "v108_calibrated_confidence",
    ground_only_fusion: true,
    shared_point_free_task_adapter: $m42[0].shared_task_adapter,
    shared_point_free_task_adapter_sha256: $m42[0].shared_task_adapter_sha256,
    formal_hm3d_validation_touched: false,
    models: {"42": $m42[0], "123": $m123[0], "777": $m777[0]}
  }' >"$output/deploy_manifest.json"

printf 'ObjectNav v124 shared-task three-seed deployment package: PASS\n'
