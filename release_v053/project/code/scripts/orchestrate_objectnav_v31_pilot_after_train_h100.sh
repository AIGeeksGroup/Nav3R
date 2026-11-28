#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
state="$runtime/orchestration_v31_20260816"
train_root="$runtime/ptv3/candidate_local_online_v31_mtu3d_official_20260816"
while [[ ! -f "$state/objectnav_v31_train.pass" ]]; do
  sleep 30
done
for seed in 42 123 777; do
  test -s "$train_root/seed${seed}/best_adapter.pt"
done
if [[ -f "$state/objectnav_v31_pilot.pass" ]]; then
  printf 'ObjectNav v31 pilot already complete\n'
  exit 0
fi
OBJECTNAV_V31_TRAIN_ROOT="$train_root" \
  bash "$code/scripts/run_objectnav_three_seed_pilot_v31_h100.sh" \
  >"$state/objectnav_v31_pilot.log" 2>&1
touch "$state/objectnav_v31_pilot.pass"
printf 'ObjectNav v31 two-episode successor pilot: PASS\n'
