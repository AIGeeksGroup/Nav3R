#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
stage2="$runtime/mtu3d/checkpoints/stage2-pretrain-all/pytorch_model.bin"
sonata="$runtime/ptv3/checkpoints/sonata.pth"
output="$runtime/ptv3/objectnav_v117_full_deploy_three_seed_20260818"

test -s "$stage2"
test -s "$sonata"
mkdir -p "$output"

package_seed() {
  local seed="$1"
  local default_ranker="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  local ranker="$default_ranker"
  if [[ "$seed" == "777" && -n "${OBJECTNAV_V117_SEED777_RANKER_ROOT:-}" ]]; then
    ranker="$OBJECTNAV_V117_SEED777_RANKER_ROOT"
  fi
  local gate="$runtime/ptv3/objectnav_v116_full_accum8_from_v110_seed${seed}_20260818"
  local destination="$output/seed${seed}"
  mkdir -p "$destination"
  for file in \
    "$ranker/best_point_ranker.pt" \
    "$ranker/training_report.json" \
    "$gate/best_v108_gates.pt" \
    "$gate/training_report.json"; do
    test -s "$file"
  done
  jq -e '.status == "phase1_ready" and .best_selection.strict_fusion_gate.passed == true' \
    "$gate/training_report.json" >/dev/null
  "$python" "$code/scripts/package_objectnav_v105_deploy.py" \
    --project-root "$code" \
    --point-ranker-checkpoint "$ranker/best_point_ranker.pt" \
    --point-ranker-report "$ranker/training_report.json" \
    --gate-checkpoint "$gate/best_v108_gates.pt" \
    --gate-report "$gate/training_report.json" \
    --stage2-checkpoint "$stage2" \
    --sonata-checkpoint "$sonata" \
    --output "$destination/adapter_v108.pt" \
    --manifest "$destination/manifest.json"
}

for seed in 42 123 777; do
  package_seed "$seed"
done

jq -n \
  --slurpfile m42 "$output/seed42/manifest.json" \
  --slurpfile m123 "$output/seed123/manifest.json" \
  --slurpfile m777 "$output/seed777/manifest.json" \
  '{
    schema: "nav3r-objectnav-v117-full-three-seed-deploy-manifest/v1",
    status: "pass",
    fusion_variant: "v108_calibrated_confidence",
    ground_only_fusion: false,
    formal_hm3d_validation_touched: false,
    models: {
      "42": $m42[0],
      "123": $m123[0],
      "777": $m777[0]
    }
  }' >"$output/deploy_manifest.json"

printf 'ObjectNav v117 full three-seed deployment package: PASS\n'
