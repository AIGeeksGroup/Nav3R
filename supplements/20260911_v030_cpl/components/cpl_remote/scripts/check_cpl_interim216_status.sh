#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
missing="$cpl/scripts/cpl_missing_indices.py"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
selection="$cpl/selections/v191_cpl_interim216_val36.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
interim="$runtime/objectnav_hm3d_v2/v191_cpl_interim216_val36_r1_20260902"
controller_pid="${CPL_CONTROLLER_PID:-3896930}"
tmp="/tmp/nav3r_cpl_interim_status_${$}"
mkdir -p "$tmp"

printf 'CONTROLLER\n'
ps -p "$controller_pid" -o pid=,ppid=,pgid=,stat=,etime=,cmd= || true
printf 'ROLLOUT_SLOTS alive='
{ pgrep -g "$controller_pid" -af 'run_cpl_condition_resume[.]sh' 2>/dev/null || true; } | awk 'NF {n++} END {print n+0}'
summary() {
  "$python" "$missing" --selection "$2" --condition-root "$3" --indices "$4" --summary "$tmp/$1.json" >/dev/null
  jq -r '"PROGRESS '"$1"' complete=\(.completed_count)/\(.requested_count) missing=\(.missing_count) record_files=\(.record_file_count)"' "$tmp/$1.json"
}
for condition in baseline correct; do
  summary "prior66_${condition}" "$panel" "$v187/$condition" 0-65
  summary "interim216_${condition}" "$selection" "$interim/$condition" 0-215
done
printf 'ATTEMPT_FAILURES_R6\n'
find "$v187" "$interim" -type f -name '*r6_interim216_attempt_status.tsv' -print0 2>/dev/null \
  | xargs -0 -r awk -F '\t' '$3 != 0 {print FILENAME ":" $0}' | tail -n 30 || true
printf 'RECENT_CRITICAL_ERRORS\n'
find "$v187/logs" "$interim/logs" -type f -name '*r6_interim216*.log' -mmin -35 -print0 2>/dev/null \
  | xargs -0 -r grep -H -E 'Traceback|CUDA out of memory|OutOfMemory|core dumped|Aborted|exit code 134' | tail -n 30 || true
printf 'VIDEO_COUNTS\n'
for path in "$v187" "$interim"; do printf '%s=' "$(basename "$path")"; find "$path" -type f -name '*.mp4' | wc -l; done
printf 'GPU\n'
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
printf 'METRICS_READ_OR_USED=false\n'
