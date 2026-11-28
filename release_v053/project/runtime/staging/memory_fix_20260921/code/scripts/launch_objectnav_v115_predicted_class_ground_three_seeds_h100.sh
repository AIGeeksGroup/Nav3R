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
  local default_ranker="$runtime/ptv3/objectnav_v110_accum8_v107_lr3e4_type3_seed${seed}_20260817"
  local ranker="$default_ranker"
  if [[ "$seed" == "777" && -n "${OBJECTNAV_V115_SEED777_RANKER_ROOT:-}" ]]; then
    ranker="$OBJECTNAV_V115_SEED777_RANKER_ROOT"
  fi
  local output="$runtime/ptv3/objectnav_v115_predictedclass_accum8_groundonly_from_v110_seed${seed}_20260817"
  test -s "$ranker/best_point_ranker.pt"
  test -s "$ranker/training_report.json"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'seed %s predicted-class fusion already running as pid %s\n' \
      "$seed" "$(<"$output/pid")"
    return
  fi
  (
    export OBJECTNAV_V103_RANKER_ROOT="$ranker"
    export OBJECTNAV_V103_OUTPUT="$output"
    export OBJECTNAV_V103_GPU="$gpu"
    export OBJECTNAV_V103_SEED="$seed"
    export OBJECTNAV_V103_STEPS=6000
    export OBJECTNAV_V103_SELECTION_INTERVAL=1000
    export OBJECTNAV_V103_GRADIENT_ACCUMULATION_ROWS=8
    export OBJECTNAV_V103_FUSION_VARIANT=v115_predicted_class_calibrated
    export OBJECTNAV_V103_GROUND_ONLY=1
    exec bash "$launcher"
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched seed %s predicted-class ground-only fusion on GPU %s as pid %s\n' \
    "$seed" "$gpu" "$pid"
}

requested_seeds="${OBJECTNAV_V115_SEEDS:-42 123 777}"
for seed in $requested_seeds; do
  case "$seed" in
    42) launch_seed 42 "${OBJECTNAV_V115_GPU42:-1}" ;;
    123) launch_seed 123 "${OBJECTNAV_V115_GPU123:-2}" ;;
    777) launch_seed 777 "${OBJECTNAV_V115_GPU777:-7}" ;;
    *) printf 'unsupported v115 seed: %s\n' "$seed" >&2; exit 2 ;;
  esac
done
