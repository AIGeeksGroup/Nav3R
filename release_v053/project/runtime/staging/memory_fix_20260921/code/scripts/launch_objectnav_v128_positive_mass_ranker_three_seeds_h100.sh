#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v102_hierarchical_multipositive_seed42_h100.sh"
sampled_rows="${OBJECTNAV_V128_SAMPLED_ROWS:-24000}"
selection_interval="${OBJECTNAV_V128_SELECTION_INTERVAL:-4000}"
test -s "$launcher"

launch_seed() {
  local seed="$1" gpu="$2"
  local output="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed${seed}_20260818"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'v128 seed %s already running as pid %s\n' "$seed" "$(<"$output/pid")"
    return
  fi
  (
    export OBJECTNAV_V102_OUTPUT="$output"
    export OBJECTNAV_V102_GPU="$gpu"
    export OBJECTNAV_V102_SEED="$seed"
    export OBJECTNAV_V102_STEPS="$sampled_rows"
    export OBJECTNAV_V102_SELECTION_INTERVAL="$selection_interval"
    export OBJECTNAV_V102_GRADIENT_ACCUMULATION_ROWS=8
    export OBJECTNAV_V102_LEARNING_RATE=3e-4
    export OBJECTNAV_V102_TYPE_DECISION_WEIGHT=3.0
    export OBJECTNAV_V102_WITHIN_TYPE_WEIGHT=1.0
    export OBJECTNAV_V102_TYPE_CONTROL_WEIGHT=1.0
    export OBJECTNAV_V102_RANKER_VARIANT=v107_max_type_hierarchical
    export OBJECTNAV_V102_POSITIVE_SET_OBJECTIVE=probability_mass
    exec bash "$launcher"
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched v128 positive-mass seed %s on GPU %s as pid %s\n' \
    "$seed" "$gpu" "$pid"
}

requested_seeds="${OBJECTNAV_V128_SEEDS:-42 123 777}"
for seed in $requested_seeds; do
  case "$seed" in
    42) launch_seed 42 "${OBJECTNAV_V128_GPU42:-3}" ;;
    123) launch_seed 123 "${OBJECTNAV_V128_GPU123:-5}" ;;
    777) launch_seed 777 "${OBJECTNAV_V128_GPU777:-7}" ;;
    *) printf 'unsupported v128 seed: %s\n' "$seed" >&2; exit 2 ;;
  esac
done
