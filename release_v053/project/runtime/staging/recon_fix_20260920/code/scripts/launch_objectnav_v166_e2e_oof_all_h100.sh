#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V166_CODE:-$root/runtime/staging/v166_joint_action_fusion_20260819}"
controller="$root/runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819"
mkdir -p "$controller"

jobs=(
  "42 0 4" "42 1 5" "42 2 6" "42 3 7"
  "42 4 4" "123 0 5" "123 1 6" "123 2 7"
  "123 3 4" "123 4 5" "777 0 6" "777 1 7"
  "777 2 4" "777 3 7" "777 4 6"
)

for job in "${jobs[@]}"; do
  read -r seed fold gpu <<<"$job"
  name="seed${seed}_fold${fold}_gpu${gpu}"
  nohup bash "$code/scripts/launch_objectnav_v166_e2e_oof_pipeline_h100.sh" \
    "$seed" "$fold" "$gpu" >"$controller/${name}.log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" >"$controller/${name}.pid"
  printf 'seed=%s fold=%s gpu=%s pid=%s\n' "$seed" "$fold" "$gpu" "$pid"
  # Avoid a simultaneous 15-process checkpoint/data-cache I/O spike while
  # keeping every fold effectively concurrent on GPU4-7.
  sleep 3
done
