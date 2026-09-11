#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
out="$root/runtime/orchestration/objectnav_v150_repair_video_and_resume_gate_20260818"
mkdir -p "$out"
nohup bash "$root/code/scripts/run_objectnav_v150_repair_video_and_resume_gate_h100.sh" \
  >"$out/run.log" 2>&1 &
printf '%s\n' "$!" >"$out/pid"
printf 'launched objectnav v150 repair/resume pid=%s\n' "$!"
