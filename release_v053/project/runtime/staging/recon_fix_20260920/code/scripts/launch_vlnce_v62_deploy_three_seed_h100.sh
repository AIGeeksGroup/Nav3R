#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
oof_ranker="$runtime/ptv3/vlnce_v59_instruction_ranker_oof5_three_seed_20260817/oof_three_seed_report.json"
oof_bridge="$runtime/ptv3/vlnce_v60_instruction_bridge_oof5_three_seed_20260817/oof_three_seed_report.json"
task_root="$runtime/ptv3/vlnce_v62_task_adapter_deploy_20260817"
ranker_root="$runtime/ptv3/vlnce_v62_instruction_ranker_deploy_three_seed_20260817"
bridge_root="$runtime/ptv3/vlnce_v62_instruction_bridge_deploy_three_seed_20260817"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
seeds=(42 123 777)

"$python" - "$oof_ranker" "$oof_bridge" <<'PY'
import json, sys
for path in sys.argv[1:]:
    if json.load(open(path, encoding='utf-8')).get('status') != 'pass':
        raise SystemExit(f'VLN deploy prerequisite failed: {path}')
PY
mkdir -p "$task_root/fold0"
VLNCE_V61_TASK_ROOT="$task_root" VLNCE_V61_FOLD_COUNT=1 \
  bash "$code/scripts/run_train_vlnce_task_adapter_v61_h100.sh" \
    0 3 >"$task_root/fold0/train.log" 2>&1
"$python" - "$task_root/fold0/training_report.json" <<'PY'
import json, sys
if not json.load(open(sys.argv[1], encoding='utf-8'))['selection']['gate']['passed']:
    raise SystemExit('VLN deploy point-free task adapter gate failed')
PY

pids=(); index=0
for seed in "${seeds[@]}"; do
  output="$ranker_root/seed${seed}/fold0"; mkdir -p "$output"
  VLNCE_V59_RANKER_ROOT="$ranker_root" VLNCE_V59_FOLD_COUNT=1 \
    bash "$code/scripts/run_train_vlnce_instruction_ranker_v59_h100.sh" \
      "$seed" "$((4 + index))" 0 >"$output/train.log" 2>&1 &
  pids+=("$!"); index=$((index + 1))
done
for pid in "${pids[@]}"; do wait "$pid"; done
for seed in "${seeds[@]}"; do
  "$python" - "$ranker_root/seed${seed}/fold0/training_report.json" <<'PY'
import json, sys
if not json.load(open(sys.argv[1], encoding='utf-8'))['best_selection']['strict_information_gate']['passed']:
    raise SystemExit('VLN deploy v59 information gate failed')
PY
done

pids=(); index=0
for seed in "${seeds[@]}"; do
  output="$bridge_root/seed${seed}/fold0"; mkdir -p "$output"
  VLNCE_V59_RANKER_ROOT="$ranker_root" VLNCE_V61_TASK_ROOT="$task_root" \
  VLNCE_V60_BRIDGE_ROOT="$bridge_root" VLNCE_V60_FOLD_COUNT=1 \
    bash "$code/scripts/run_train_vlnce_instruction_bridge_v60_h100.sh" \
      "$seed" "$((4 + index))" 0 >"$output/train.log" 2>&1 &
  pids+=("$!"); index=$((index + 1))
done
for pid in "${pids[@]}"; do wait "$pid"; done
for seed in "${seeds[@]}"; do
  "$python" - "$bridge_root/seed${seed}/fold0/training_report.json" <<'PY'
import json, sys
if json.load(open(sys.argv[1], encoding='utf-8')).get('status') != 'pass':
    raise SystemExit('VLN deploy v60 bridge gate failed')
PY
done
