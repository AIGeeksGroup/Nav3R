#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v102_hierarchical_multipositive_seed42_h100.sh"
output="$runtime/ptv3/objectnav_v110r_accum8_v107_lr3e4_type3_seed777_gpu7_20260817"

test -s "$launcher"
mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'seed 777 replica already running as pid %s\n' "$(<"$output/pid")"
  exit 0
fi
(
  export OBJECTNAV_V102_OUTPUT="$output"
  export OBJECTNAV_V102_GPU=7
  export OBJECTNAV_V102_SEED=777
  export OBJECTNAV_V102_STEPS=24000
  export OBJECTNAV_V102_SELECTION_INTERVAL=4000
  export OBJECTNAV_V102_GRADIENT_ACCUMULATION_ROWS=8
  export OBJECTNAV_V102_LEARNING_RATE=3e-4
  export OBJECTNAV_V102_TYPE_DECISION_WEIGHT=3.0
  export OBJECTNAV_V102_WITHIN_TYPE_WEIGHT=1.0
  export OBJECTNAV_V102_TYPE_CONTROL_WEIGHT=1.0
  export OBJECTNAV_V102_RANKER_VARIANT=v107_max_type_hierarchical
  exec bash "$launcher"
) >"$output/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched deterministic seed 777 replica on GPU 7 as pid %s\n' "$pid"

