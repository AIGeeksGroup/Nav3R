#!/usr/bin/env bash
set -euo pipefail

# Read-only progress monitor.  It deliberately inspects only immutable episode
# identities and status=complete; no navigation metric is loaded.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
missing_tool="$cpl/scripts/cpl_missing_indices.py"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
fresh="$cpl/selections/v191_cpl_fresh917.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
v191="$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901"
status_dir="/tmp/nav3r_cpl_status_${$}"
controller_pid="${CPL_CONTROLLER_PID:-3750219}"
mkdir -p "$status_dir"

printf 'CONTROLLER\n'
ps -p "$controller_pid" -o pid=,ppid=,pgid=,stat=,etime=,cmd= || true
printf 'ROLLOUT_SLOTS alive='
{ pgrep -g "$controller_pid" -af 'run_cpl_condition_resume[.]sh' 2>/dev/null || true; } \
  | awk 'NF {count++} END {print count+0}'

summarize() {
  local label="$1" selection="$2" root_path="$3" indices="$4" summary
  summary="$status_dir/${label}.json"
  "$python" "$missing_tool" --selection "$selection" \
    --condition-root "$root_path" --indices "$indices" --summary "$summary" \
    >/dev/null
  jq -r '"PROGRESS '"$label"' complete=\(.completed_count)/\(.requested_count) missing=\(.missing_count) record_files=\(.record_file_count)"' "$summary"
}

for condition in baseline correct coordinate; do
  summarize "v187_${condition}" "$panel" "$v187/$condition" 0-65
done
for condition in raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3; do
  summarize "v189_${condition}" "$panel" "$v189/$condition" 0-65
done
for condition in baseline correct; do
  summarize "v191_${condition}" "$fresh" "$v191/$condition" 0-916
done

printf 'ATTEMPT_FAILURES_R5_INDEPENDENTQ\n'
find "$v187" "$v189" "$v191" -type f -name '*r5_independentq_attempt_status.tsv' -print0 \
  | xargs -0 -r awk -F '\t' '$3 != 0 {print FILENAME ":" $0}' \
  | tail -n 30 || true
printf 'RECENT_CRITICAL_ERRORS\n'
find "$v187/logs" "$v189/logs" "$v191/logs" -type f -name '*r5_independentq*.log' -mmin -35 -print0 2>/dev/null \
  | xargs -0 -r grep -H -E 'Traceback|CUDA out of memory|OutOfMemory|core dumped|Aborted|exit code 134' \
  | tail -n 30 || true
printf 'VIDEO_COUNTS\n'
for path in "$v187" "$v189" "$v191"; do
  printf '%s=' "$(basename "$path")"
  find "$path" -type f -name '*.mp4' | wc -l
done
printf 'GPU\n'
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader
printf 'METRICS_READ_OR_USED=false\n'
