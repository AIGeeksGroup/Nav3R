#!/usr/bin/env bash
set -euo pipefail

recovery=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/recovery_v182_v191_20260831
for directory in \
  "$recovery/original_runs/v187_main66" \
  "$recovery/original_runs/v187_coordinate66" \
  "$recovery/original_runs/v189_ablation66" \
  "$recovery/original_runs/v191_fresh320_full386"
do
  echo "=== $directory ==="
  find -L "$directory" -maxdepth 2 -type f \
    \( -name '*selection*.json' -o -name '*preregistration*.json' \
       -o -name 'analysis.json' -o -name 'records.jsonl' \) \
    -printf '%P\n' | sort | head -160
done
