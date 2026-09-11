#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v102_hierarchical_multipositive_seed42_h100.sh"

# v110 changes only optimizer sampling: eight independent decision rows form
# one mean-gradient update.  The data split, architecture, losses, absolute
# checkpoint gate, and hidden final controls remain identical to v109b.
sampled_rows="${OBJECTNAV_V110_SAMPLED_ROWS:-24000}"
selection_interval="${OBJECTNAV_V110_SELECTION_INTERVAL:-4000}"
accumulation_rows="${OBJECTNAV_V110_ACCUMULATION_ROWS:-8}"
learning_rate="${OBJECTNAV_V110_LEARNING_RATE:-3e-4}"

test -s "$launcher"

launch_seed() {
  local seed="$1"
  local gpu="$2"
  local output="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'seed %s already running as pid %s\n' "$seed" "$(<"$output/pid")"
    return
  fi
  (
    export OBJECTNAV_V102_OUTPUT="$output"
    export OBJECTNAV_V102_GPU="$gpu"
    export OBJECTNAV_V102_SEED="$seed"
    export OBJECTNAV_V102_STEPS="$sampled_rows"
    export OBJECTNAV_V102_SELECTION_INTERVAL="$selection_interval"
    export OBJECTNAV_V102_GRADIENT_ACCUMULATION_ROWS="$accumulation_rows"
    export OBJECTNAV_V102_LEARNING_RATE="$learning_rate"
    export OBJECTNAV_V102_TYPE_DECISION_WEIGHT=3.0
    export OBJECTNAV_V102_WITHIN_TYPE_WEIGHT=1.0
    export OBJECTNAV_V102_TYPE_CONTROL_WEIGHT=1.0
    export OBJECTNAV_V102_RANKER_VARIANT=v107_max_type_hierarchical
    exec bash "$launcher"
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched seed %s on physical GPU %s as pid %s\n' "$seed" "$gpu" "$pid"
}

launch_seed 42 1
launch_seed 123 2
launch_seed 777 3
