#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v103_hierarchical_logit_fusion_seed42_h100.sh"
ranker="$runtime/ptv3/objectnav_v107_max_type_multipositive_dev_seed42_20260817"
output="$runtime/ptv3/objectnav_v108d_full_taskselect_replica_from_v107_seed42_20260817"

test -s "$launcher"
test -s "$ranker/best_point_ranker.pt"
test -s "$ranker/training_report.json"
mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'v108 full replica already running as pid %s\n' "$(<"$output/pid")"
  exit 0
fi

(
  export OBJECTNAV_V103_RANKER_ROOT="$ranker"
  export OBJECTNAV_V103_OUTPUT="$output"
  export OBJECTNAV_V103_GPU=5
  export OBJECTNAV_V103_SEED=42
  export OBJECTNAV_V103_STEPS=1500
  export OBJECTNAV_V103_SELECTION_INTERVAL=500
  export OBJECTNAV_V103_FUSION_VARIANT=v108_calibrated_confidence
  export OBJECTNAV_V103_GROUND_ONLY=0
  exec bash "$launcher"
) >"$output/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched deterministic v108 full replica on physical GPU 5 as pid %s\n' "$pid"

