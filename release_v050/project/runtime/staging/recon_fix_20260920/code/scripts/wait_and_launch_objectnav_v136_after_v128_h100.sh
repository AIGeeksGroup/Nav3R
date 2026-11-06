#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
launcher="$root/code/scripts/launch_objectnav_v136_v132_positive_mass_fusion_h100.sh"
state="$runtime/ptv3/objectnav_v136_wait_after_v128_20260818"
mkdir -p "$state"
test -s "$launcher"
printf '%s\n' "$$" >"$state/monitor.pid"

seeds=(42 123 777)
for ((attempt=1; attempt<=1440; attempt++)); do
  ready=1
  for seed in "${seeds[@]}"; do
    ranker="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed${seed}_20260818"
    report="$ranker/training_report.json"
    if [[ -s "$report" ]]; then
      if ! jq -e '
        .status == "complete" and
        .positive_set_objective == "probability_mass" and
        .best_selection.strict_information_gate.passed == true and
        (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.coordinate_shuffle.top1_accuracy) >= 0.01 and
        (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.semantic_shuffle.top1_accuracy) >= 0.01 and
        (.best_selection.conditions.correct.top1_accuracy - .best_selection.conditions.ptv3_backbone_zero.top1_accuracy) >= 0.03
      ' "$report" >/dev/null; then
        printf 'v128 seed %s completed but failed its strict point-information gate\n' "$seed" \
          | tee "$state/failure.txt" >&2
        exit 2
      fi
      continue
    fi
    ready=0
    if [[ -s "$ranker/pid" ]] && ! kill -0 "$(<"$ranker/pid")" 2>/dev/null; then
      printf 'v128 seed %s exited without a training report\n' "$seed" \
        | tee "$state/failure.txt" >&2
      tail -n 40 "$ranker/run.log" >&2 || true
      exit 3
    fi
  done
  if ((ready == 1)); then
    printf '%s all v128 seeds passed; launching v136 fusion\n' "$(date -u +%FT%TZ)" \
      | tee "$state/selection.txt"
    bash "$launcher" | tee "$state/launch.log"
    exit 0
  fi
  sleep 20
done

printf 'v128 wait timed out\n' | tee "$state/failure.txt" >&2
exit 4
