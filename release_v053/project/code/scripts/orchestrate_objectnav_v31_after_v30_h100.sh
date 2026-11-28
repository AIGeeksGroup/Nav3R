#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  printf 'usage: %s V30_SEED42_PID V30_SEED123_PID V30_SEED777_PID\n' "$0" >&2
  exit 2
fi
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
state="$runtime/orchestration_v31_20260816"
v30="$runtime/ptv3/candidate_local_online_v30_mtu3d_official_20260816"
v31="$runtime/ptv3/candidate_local_online_v31_mtu3d_official_20260816"
mkdir -p "$state" "$v31/logs"

pids=("$@")
while :; do
  live=0
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then live=$((live + 1)); fi
  done
  printf '%s ObjectNav v30 training processes live: %s\n' "$(date -Is)" "$live"
  if [[ "$live" -eq 0 ]]; then break; fi
  sleep 30
done
for seed in 42 123 777; do
  test -s "$v30/seed${seed}/best_adapter.pt"
  test -s "$v30/seed${seed}/training_report.json"
done
touch "$state/objectnav_v30_training_outputs.pass"

bash "$code/scripts/launch_train_objectnav_candidate_v31_h100.sh" \
  >"$state/objectnav_v31_train.log" 2>&1
touch "$state/objectnav_v31_train.pass"
if [[ ! -f "$state/objectnav_v31_pilot.pass" ]]; then
  OBJECTNAV_V31_TRAIN_ROOT="$v31" \
    bash "$code/scripts/run_objectnav_three_seed_pilot_v31_h100.sh" \
    >"$state/objectnav_v31_pilot.log" 2>&1
  touch "$state/objectnav_v31_pilot.pass"
fi
printf 'ObjectNav v31 successor training: PASS\n'
