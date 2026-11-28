#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
capture="${OBJECTNAV_V30_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v30_mtu3d_official120_20260816}"
train_root="${OBJECTNAV_V30_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v30_mtu3d_official_20260816}"

test -s "$capture/teacher_labels_complete120.jsonl"
test -s "$capture/teacher_merge_report.json"
test -s "$capture/cache_audit.json"
test -s "$capture/zplusm_quality_complete120.json"
test -s "$capture/wrong_scene_bank_safe.jsonl"
test -s "$capture/wrong_scene_bank_report.json"
mkdir -p "$train_root/logs"

seeds=(42 123 777)
gpus=(3 4 5)
pids=()
for index in 0 1 2; do
  seed="${seeds[$index]}"
  gpu="${gpus[$index]}"
  OBJECTNAV_V30_CAPTURE_ROOT="$capture" \
  OBJECTNAV_V30_TRAIN_ROOT="$train_root" \
    bash "$code/scripts/run_train_online_candidate_v30_ggf_h100.sh" \
      "$seed" "$gpu" >"$train_root/logs/seed${seed}.log" 2>&1 &
  pids+=("$!")
done

status=0
for index in 0 1 2; do
  if ! wait "${pids[$index]}"; then
    printf 'seed %s training failed\n' "${seeds[$index]}" >&2
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi
for seed in "${seeds[@]}"; do
  test -s "$train_root/seed${seed}/best_adapter.pt"
  test -s "$train_root/seed${seed}/training_report.json"
done
printf 'ObjectNav v30 three-seed training: PASS\n'
