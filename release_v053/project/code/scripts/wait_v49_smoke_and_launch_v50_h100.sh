#!/usr/bin/env bash
set -euo pipefail

smoke_watcher_pid="${1:?usage: wait_v49_smoke_and_launch_v50_h100.sh SMOKE_WATCHER_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
smoke_root="$runtime/ptv3/objectnav_v49_candidate_token_ranker_smoke250_20260817/seed42"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"

while kill -0 "$smoke_watcher_pid" 2>/dev/null; do
  printf '%s waiting_for_v49_ranker_smoke\n' "$(date --iso-8601=seconds)"
  sleep 60
done
test -s "$smoke_root/training_report.json"
"$python" "$root/code/scripts/audit_ptv3_ranker_v49_smoke.py" \
  --report "$smoke_root/training_report.json" \
  --output "$smoke_root/smoke_audit.json"
bash "$root/code/scripts/launch_ptv3_ranker_v50_oof15_h100.sh"
