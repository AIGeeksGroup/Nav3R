#!/usr/bin/env bash
set -euo pipefail

selection="${1:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
output="${2:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
condition="${3:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
worker_gpu="${4:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
render_gpu="${5:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
requested_indices="${6:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
shard_id="${7:?usage: run_cpl_condition_resume.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES SHARD_ID [MAX_ATTEMPTS]}"
max_attempts="${8:-4}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
runner="$cpl/scripts/run_cpl_condition_shard.sh"
missing_tool="$cpl/scripts/cpl_missing_indices.py"

[[ "$shard_id" =~ ^[A-Za-z0-9_.-]+$ ]]
[[ "$max_attempts" =~ ^[1-9][0-9]*$ ]]
for path in "$selection" "$runner" "$missing_tool"; do test -s "$path"; done
mkdir -p "$output/logs" "$output/resume"

condition_root="$output/$condition"
for ((attempt=1; attempt<=max_attempts; attempt++)); do
  summary="$output/resume/${condition}_${shard_id}_before_attempt${attempt}.json"
  missing="$($python "$missing_tool" --selection "$selection" \
    --condition-root "$condition_root" --indices "$requested_indices" \
    --summary "$summary")"
  if [[ -z "$missing" ]]; then
    date -Is > "$output/resume/${condition}_${shard_id}_complete.txt"
    printf 'resume shard complete: condition=%s shard=%s attempts_used=%s\n' \
      "$condition" "$shard_id" "$((attempt - 1))"
    exit 0
  fi

  export OBJECTNAV_CPL_SHARD_ID="$shard_id"
  export OBJECTNAV_CPL_ATTEMPT_TAG="attempt${attempt}"
  status=0
  bash "$runner" "$selection" "$output" "$condition" "$worker_gpu" \
    "$render_gpu" "$missing" \
    >"$output/logs/${condition}_${shard_id}_attempt${attempt}.log" 2>&1 || status=$?
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$attempt" "$status" "$missing" \
    >> "$output/resume/${condition}_${shard_id}_attempt_status.tsv"
done

final_summary="$output/resume/${condition}_${shard_id}_after_final_attempt.json"
missing="$($python "$missing_tool" --selection "$selection" \
  --condition-root "$condition_root" --indices "$requested_indices" \
  --summary "$final_summary")"
if [[ -n "$missing" ]]; then
  printf 'resume shard exhausted attempts: condition=%s shard=%s missing=%s\n' \
    "$condition" "$shard_id" "$missing" >&2
  exit 75
fi
date -Is > "$output/resume/${condition}_${shard_id}_complete.txt"
printf 'resume shard complete after final attempt: condition=%s shard=%s attempts_used=%s\n' \
  "$condition" "$shard_id" "$max_attempts"
