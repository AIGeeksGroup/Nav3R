#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$cpl/selections/v191_cpl_remainder701.json"
tool="$cpl/scripts/cpl_missing_indices.py"
output="$runtime/objectnav_hm3d_v2/v191_cpl_remainder701_val36_r1_20260905"

for condition in baseline correct; do
  missing="$($python "$tool" --selection "$selection" --condition-root "$output/$condition" --indices 0-700)"
  if [[ -z "$missing" ]]; then complete=701; else
    complete="$($python -c 'import sys; s=sys.argv[1]; n=sum((int(b)-int(a)+1 if "-" in p else 1) for p in s.split(",") for a,b in [p.split("-",1) if "-" in p else (p,p)]); print(701-n)' "$missing")"
  fi
  printf 'PROGRESS %s=%s/701 missing=%s\n' "$condition" "$complete" "${missing:-none}"
done
printf 'QUEUES\n'
for queue in pair67 pair45; do
  if [[ -s "$output/${queue}_completed_at.txt" ]]; then
    printf '%s complete\n' "$queue"
  else
    printf '%s pending_or_running\n' "$queue"
  fi
done
printf 'PROCESSES\n'
pgrep -af 'run_cpl_remainder701_queue_r17|remainder701_.*_r17|mtu3d_objectnav_worker.py|run_mtu3d_objectnav_ab.py' || true
printf 'GPU\n'
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
