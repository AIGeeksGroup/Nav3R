#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
launcher="$root/code/scripts/launch_objectnav_v139_v132_internal_ranker_seed_h100.sh"
ranker_root="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed42_20260818"
output="$runtime/ptv3/objectnav_v139_v132_internal_v107_seed42_20260818"
wait_log="$runtime/ptv3/objectnav_v139_seed42_waiter_20260818.log"

while [[ ! -s "$ranker_root/training_report.json" ]]; do
  if [[ -s "$ranker_root/pid" ]] && ! kill -0 "$(<"$ranker_root/pid")" 2>/dev/null; then
    printf 'v128 seed42 exited without a report\n' >>"$wait_log"
    exit 3
  fi
  sleep 60
done

mkdir -p "$output"
set +e
bash "$launcher" 42 "${OBJECTNAV_V139_GPU42:-6}" \
  >"$output/run.log" 2>&1 < /dev/null
rc=$?
set -e
printf 'v139 seed42 launcher exit=%s\n' "$rc" >>"$wait_log"
exit "$rc"
