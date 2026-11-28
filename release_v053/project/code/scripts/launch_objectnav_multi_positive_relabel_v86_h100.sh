#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
output="${OBJECTNAV_V86_OUTPUT_ROOT:-$capture/multi_positive_v86_20260817}"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
shard_count="${OBJECTNAV_V86_SHARD_COUNT:-30}"

mkdir -p "$output"
export PYTHONPATH="$code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

pids=()
for ((index=0; index<shard_count; index++)); do
  shard="$output/shard${index}"
  mkdir -p "$shard"
  "$python" "$code/scripts/relabel_objectnav_multi_positive_v86.py" \
    --labels "$capture/teacher_labels_complete600.jsonl" \
    --selection "$capture/train_selection30.json" \
    --records-root "$capture" \
    --scene-root "$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d" \
    --output "$shard/labels.jsonl" \
    --report "$shard/report.json" \
    --scene-shard-count "$shard_count" \
    --scene-shard-index "$index" \
    >"$shard/launcher.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" != 0 ]]; then
  printf 'one or more v86 relabel shards failed\n' >&2
  exit 1
fi

"$python" "$code/scripts/merge_objectnav_multi_positive_v86.py" \
  --source-labels "$capture/teacher_labels_complete600.jsonl" \
  --shard-root "$output" \
  --shard-count "$shard_count" \
  --output "$output/teacher_labels_multi_positive_v86.jsonl" \
  --report "$output/merge_report.json"
