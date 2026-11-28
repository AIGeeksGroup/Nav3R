#!/usr/bin/env bash
set -euo pipefail

name="${1:?condition name required}"
gpu="${2:?GPU required}"
indices="${3:?indices required}"
shard="${4:?shard required}"
split="${5:?split required}"
condition_root="${6:?condition output root required}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
main_exp="$runtime/vlnce/nav3r_v61_instruction_fusion_20260817"
bridge_root="$runtime/ptv3/vlnce_v62_instruction_bridge_deploy_three_seed_20260817"
task_adapter="$runtime/ptv3/vlnce_v62_task_adapter_deploy_20260817/fold0/best_task_adapter.pt"
wrong_bank="$main_exp/train_capture/wrong_scene_bank_safe.jsonl"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
policy=mtu3d_baseline
control=none
adapter="$placeholder"

if [[ "$name" != baseline ]]; then
  seed="${name##*_}"
  if [[ "$seed" != 42 && "$seed" != 123 && "$seed" != 777 ]]; then
    printf 'invalid v63 condition seed: %s\n' "$name" >&2
    exit 2
  fi
  policy=nav3r_zplusm_mtu3d
  adapter="$bridge_root/seed${seed}/fold0/best_adapter_v60.pt"
  if [[ "$name" == correct_* ]]; then
    control=none
  else
    control="${name%_$seed}"
  fi
fi
test -s "$adapter"
test -s "$task_adapter"
selection_args=()
if [[ "$split" == val_seen ]]; then
  selection_args=(VLNCE_DEV_SELECTION="$main_exp/val_seen_selection12.json")
elif [[ "$split" == val_unseen ]]; then
  selection_args=(VLNCE_VAL_SELECTION="$main_exp/val_unseen_selection60.json")
else
  printf 'invalid v63 split: %s\n' "$split" >&2
  exit 2
fi
wrong_args=()
if [[ "$control" == wrong_scene_* ]]; then
  test -s "$wrong_bank"
  wrong_args=(VLNCE_WRONG_SCENE_BANK="$wrong_bank")
fi
mkdir -p "$condition_root"
env "${selection_args[@]}" "${wrong_args[@]}" \
  VLNCE_EXP_ROOT="$condition_root" VLNCE_SPLIT="$split" \
  VLNCE_ADAPTER="$adapter" VLNCE_TASK_ADAPTER="$task_adapter" \
  VLNCE_POINT_CONTROL="$control" \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
      run "$policy" "$gpu" "$indices" "$shard"
