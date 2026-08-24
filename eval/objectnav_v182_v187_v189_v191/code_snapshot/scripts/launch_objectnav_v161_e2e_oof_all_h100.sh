#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V161_CODE:-$root/runtime/staging/v161_online_action_aligned_20260819}"
run_root="$root/runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_controller_20260819"
mkdir -p "$run_root"

# GPU0 currently has insufficient free memory.  Each remaining GPU receives a
# deterministic queue; no pipeline is duplicated across queues.
jobs=(
  "42 0" "42 1" "42 2" "42 3" "42 4"
  "123 0" "123 1" "123 2" "123 3" "123 4"
  "777 0" "777 1" "777 2" "777 3" "777 4"
)
gpus=(1 2 3 4 5 6 7)

for queue_index in "${!gpus[@]}"; do
  gpu="${gpus[$queue_index]}"
  queue="$run_root/gpu${gpu}_queue.sh"
  {
    printf '#!/usr/bin/env bash\nset -euo pipefail\n'
    for job_index in "${!jobs[@]}"; do
      if (( job_index % ${#gpus[@]} == queue_index )); then
        read -r seed fold <<<"${jobs[$job_index]}"
        printf 'bash %q %q %q %q\n' \
          "$code/scripts/launch_objectnav_v161_e2e_oof_pipeline_h100.sh" \
          "$seed" "$fold" "$gpu"
      fi
    done
  } >"$queue"
  chmod +x "$queue"
  nohup bash "$queue" >"$run_root/gpu${gpu}.log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" >"$run_root/gpu${gpu}.pid"
  printf 'gpu=%s pid=%s log=%s\n' "$gpu" "$pid" "$run_root/gpu${gpu}.log"
done
