#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
controller="$root/runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819"

printf 'COMPLETED_REPORTS\n'
find "$root/runtime/ptv3" -maxdepth 2 \
  -path '*/objectnav_v166_joint_action_e2e_oof_seed*_fold*_20260819/training_report.json' \
  -type f | wc -l

printf 'LIVE_PIPELINES\n'
live=0
while IFS= read -r file; do
  pid="$(cat "$file")"
  if kill -0 "$pid" 2>/dev/null; then
    printf '%s:%s\n' "$(basename "$file" .pid)" "$pid"
    live=$((live + 1))
  fi
done < <(find "$controller" -maxdepth 1 -name '*.pid' -type f | sort)
printf 'LIVE_COUNT=%s\n' "$live"

printf 'GPU\n'
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader | tail -n 4

printf 'PROGRESS\n'
shopt -s nullglob
for file in "$root/runtime/ptv3"/objectnav_v166_joint_action_e2e_oof_seed*_fold*_20260819/run.log; do
  count="$(grep -c '"step"' "$file" 2>/dev/null || true)"
  if [[ "$count" -gt 0 ]]; then
    last="$(grep '"step"' "$file" | tail -n 1 | sed -E 's/.*"step": ([0-9]+).*/\1/')"
    printf '%s records=%s last=%s\n' "$(basename "$(dirname "$file")")" "$count" "$last"
  fi
done

printf 'ERRORS\n'
rg -n 'Traceback|CUDA out of memory|RuntimeError|Killed|No space left|FAILED|Error' \
  "$controller" \
  "$root/runtime/ptv3"/objectnav_v166_joint_action_e2e_oof_seed*_fold*_20260819/run.log \
  2>/dev/null | head -n 40 || true
