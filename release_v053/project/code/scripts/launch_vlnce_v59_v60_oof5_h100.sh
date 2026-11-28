#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
task_root="$runtime/ptv3/vlnce_v61_task_adapter_oof5_20260817"
ranker_root="$runtime/ptv3/vlnce_v59_instruction_ranker_oof5_three_seed_20260817"
bridge_root="$runtime/ptv3/vlnce_v60_instruction_bridge_oof5_three_seed_20260817"
seeds=(42 123 777)

mkdir -p "$task_root" "$ranker_root" "$bridge_root"
pids=()
for fold in $(seq 0 4); do
  output="$task_root/fold${fold}"
  mkdir -p "$output"
  bash "$code/scripts/run_train_vlnce_task_adapter_v61_h100.sh" \
    "$fold" "$((3 + fold))" >"$output/train.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for fold in $(seq 0 4); do
  "$python" - "$task_root/fold${fold}/training_report.json" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
if not r['selection']['gate']['passed']:
    raise SystemExit('OOF point-free VLN task adapter gate failed')
PY
done

pids=(); job=0
for seed in "${seeds[@]}"; do
  for fold in $(seq 0 4); do
    output="$ranker_root/seed${seed}/fold${fold}"
    mkdir -p "$output"
    bash "$code/scripts/run_train_vlnce_instruction_ranker_v59_h100.sh" \
      "$seed" "$((3 + job % 5))" "$fold" >"$output/train.log" 2>&1 &
    pids+=("$!"); job=$((job + 1))
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$python" "$code/scripts/aggregate_ptv3_candidate_ranker_v50_oof.py" \
  --root "$ranker_root" --task vlnce --seed 42 --seed 123 --seed 777 \
  --fold-count 5 --output "$ranker_root/oof_three_seed_report.json"

pids=(); job=0
for seed in "${seeds[@]}"; do
  for fold in $(seq 0 4); do
    output="$bridge_root/seed${seed}/fold${fold}"
    mkdir -p "$output"
    bash "$code/scripts/run_train_vlnce_instruction_bridge_v60_h100.sh" \
      "$seed" "$((3 + job % 5))" "$fold" >"$output/train.log" 2>&1 &
    pids+=("$!"); job=$((job + 1))
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$python" "$code/scripts/aggregate_mtu3d_ptv3_ranker_fusion_v53_oof.py" \
  --root "$bridge_root" --task vlnce --seed 42 --seed 123 --seed 777 \
  --fold-count 5 --output "$bridge_root/oof_three_seed_report.json"
