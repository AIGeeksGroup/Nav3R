#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v103_hierarchical_logit_fusion_seed42_h100.sh"

test -s "$launcher"

launch_seed() {
  local seed="$1"
  local gpu="$2"
  local ranker="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  local output="$runtime/ptv3/objectnav_v112_v108_groundonly_from_v110_seed${seed}_20260817"
  test -s "$ranker/best_point_ranker.pt"
  test -s "$ranker/training_report.json"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'seed %s ground-only fusion already running as pid %s\n' \
      "$seed" "$(<"$output/pid")"
    return
  fi
  (
    export OBJECTNAV_V103_RANKER_ROOT="$ranker"
    export OBJECTNAV_V103_OUTPUT="$output"
    export OBJECTNAV_V103_GPU="$gpu"
    export OBJECTNAV_V103_SEED="$seed"
    export OBJECTNAV_V103_STEPS=1500
    export OBJECTNAV_V103_SELECTION_INTERVAL=500
    export OBJECTNAV_V103_FUSION_VARIANT=v108_calibrated_confidence
    export OBJECTNAV_V103_GROUND_ONLY=1
    exec bash "$launcher"
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched seed %s v108 ground-only fusion on GPU %s as pid %s\n' \
    "$seed" "$gpu" "$pid"
}

requested_seeds="${OBJECTNAV_V112_SEEDS:-42 123 777}"
for seed in $requested_seeds; do
  case "$seed" in
    42) launch_seed 42 4 ;;
    123) launch_seed 123 5 ;;
    777) launch_seed 777 7 ;;
    *) printf 'unsupported v112 seed: %s\n' "$seed" >&2; exit 2 ;;
  esac
done
