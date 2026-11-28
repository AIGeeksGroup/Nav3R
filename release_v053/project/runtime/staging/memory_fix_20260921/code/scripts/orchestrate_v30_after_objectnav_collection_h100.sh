#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 5 ]]; then
  printf 'usage: %s OBJECT_COLLECTOR_PID0 ... PID4\n' "$0" >&2
  exit 2
fi

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
state="$runtime/orchestration_v30_20260816"
vln_exp="$runtime/vlnce/nav3r_v30_20260816"
vln_capture="$vln_exp/train_capture"
mkdir -p "$state" "$vln_exp/logs" "$vln_capture"

collector_pids=("$@")
while :; do
  live=0
  for pid in "${collector_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      live=$((live + 1))
    fi
  done
  printf '%s object collectors still live: %s\n' "$(date -Is)" "$live"
  if [[ "$live" -eq 0 ]]; then break; fi
  sleep 30
done

bash "$code/scripts/postprocess_objectnav_candidate_v30_h100.sh" \
  >"$state/objectnav_postprocess.log" 2>&1
touch "$state/objectnav_postprocess.pass"

bash "$code/scripts/launch_train_objectnav_candidate_v30_h100.sh" \
  >"$state/objectnav_train.log" 2>&1 &
object_train_pid="$!"
bash "$code/scripts/run_objectnav_baseline_pilot_v30_h100.sh" \
  >"$state/objectnav_baseline_pilot.log" 2>&1 &
object_baseline_pid="$!"

range_csv() { seq -s, "$1" "$2"; }
run_vln_shard() {
  local shard="$1"
  local gpu="$2"
  local begin="$3"
  local end="$4"
  VLNCE_SPLIT=train VLNCE_CAPTURE_TRAINING_ROOT="$vln_capture" \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
      run mtu3d_baseline "$gpu" "$(range_csv "$begin" "$end")" "$shard"
}

run_vln_shard 0 7 0 35 >"$vln_exp/logs/train_shard0.log" 2>&1 &
vln0="$!"
wait "$object_baseline_pid"
touch "$state/objectnav_baseline_pilot.pass"
run_vln_shard 1 6 36 71 >"$vln_exp/logs/train_shard1.log" 2>&1 &
vln1="$!"

wait "$object_train_pid"
touch "$state/objectnav_train.pass"
run_vln_shard 2 3 72 107 >"$vln_exp/logs/train_shard2.log" 2>&1 &
vln2="$!"
run_vln_shard 3 4 108 143 >"$vln_exp/logs/train_shard3.log" 2>&1 &
vln3="$!"
run_vln_shard 4 5 144 179 >"$vln_exp/logs/train_shard4.log" 2>&1 &
vln4="$!"

wait "$vln0"
wait "$vln1"
wait "$vln2"
wait "$vln3"
wait "$vln4"
touch "$state/vlnce_collection.pass"

bash "$code/scripts/postprocess_vlnce_candidate_v30_h100.sh" \
  >"$state/vlnce_postprocess.log" 2>&1
touch "$state/vlnce_postprocess.pass"

bash "$code/scripts/launch_train_vlnce_candidate_v30_h100.sh" \
  >"$state/vlnce_train.log" 2>&1 &
vln_train_pid="$!"
bash "$code/scripts/run_objectnav_three_seed_pilot_v30_h100.sh" \
  >"$state/objectnav_three_seed_pilot.log" 2>&1 &
object_pilot_pid="$!"
wait "$vln_train_pid"
touch "$state/vlnce_train.pass"
wait "$object_pilot_pid"
touch "$state/objectnav_three_seed_pilot.pass"
bash "$code/scripts/run_vlnce_four_policy_pilot_v30_h100.sh" \
  >"$state/vlnce_four_policy_pilot.log" 2>&1
touch "$state/stage1_pilots.pass"
printf 'v30 audited training and two-task pilots: PASS\n'
