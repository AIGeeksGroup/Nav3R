#!/usr/bin/env bash
set -u

hostname
date -Is
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits

for path in \
  /opt/data/gaomingju \
  /opt/data/gaomingju/Nav3R0805 \
  /home/ubuntu/Nav3R \
  /home/ubuntu/physbench_nav3r_objectnav_20260814; do
  if test -e "$path"; then
    printf 'PRESENT\t%s\n' "$path"
    ls -ld "$path"
  else
    printf 'ABSENT\t%s\n' "$path"
  fi
done

for root in /opt/data/gaomingju /home/ubuntu; do
  test -d "$root" || continue
  find "$root" -maxdepth 8 -type f \
    \( -name model.safetensors \
       -o -name best_adapter_v182.pt \
       -o -name best_objectnav_task_adapter.pt \
       -o -name run_mtu3d_objectnav_ab.py \
       -o -name re10k.ckpt \) \
    -printf 'FILE\t%p\t%s\n' 2>/dev/null | head -200
  find "$root" -maxdepth 8 -type d \
    \( -name physbench-objectnav-habitat39 \
       -o -name physbench-objectnav-mtu3d \
       -o -name physbench-nav3r-reconstruction \
       -o -name hm3d \
       -o -name processed_hm3d \
       -o -name 7scenes \
       -o -name neural_rgbd \) \
    -printf 'DIR\t%p\n' 2>/dev/null | head -200
done
