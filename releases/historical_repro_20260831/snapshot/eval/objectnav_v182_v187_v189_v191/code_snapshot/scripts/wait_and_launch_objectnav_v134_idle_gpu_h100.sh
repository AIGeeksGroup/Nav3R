#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
launcher="$code/scripts/launch_objectnav_v134_visual_semantic_taskalign_h100.sh"
state="$runtime/ptv3/objectnav_v134_idle_gpu_wait_20260818"
mkdir -p "$state"
test -s "$launcher"

read_gpu() {
  local requested="$1"
  nvidia-smi \
    --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits |
    awk -F',' -v requested="$requested" '
      {gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3)}
      $1 == requested {print $2, $3}
    '
}

for ((attempt=1; attempt<=720; attempt++)); do
  while read -r index memory utilization; do
    if ((memory > 32 || utilization != 0)); then
      continue
    fi
    sleep 10
    read -r confirmed_memory confirmed_utilization < <(read_gpu "$index")
    if ((confirmed_memory <= 32 && confirmed_utilization == 0)); then
      printf '%s launching v134 on twice-confirmed idle GPU %s (%s MiB, %s%%)\n' \
        "$(date -u +%FT%TZ)" "$index" "$confirmed_memory" \
        "$confirmed_utilization" | tee "$state/selection.txt"
      OBJECTNAV_V134_GPU="$index" bash "$launcher"
      exit 0
    fi
  done < <(
    nvidia-smi \
      --query-gpu=index,memory.used,utilization.gpu \
      --format=csv,noheader,nounits |
      awk -F',' '{gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3); print $1, $2, $3}'
  )
  sleep 20
done

printf 'no twice-confirmed idle GPU within monitor window\n' >&2
exit 1
