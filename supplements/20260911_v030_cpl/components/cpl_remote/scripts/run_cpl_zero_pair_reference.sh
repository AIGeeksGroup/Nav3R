#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
selection="$cpl/selections/v187_cpl_smoke2.json"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
smoke="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901"
reference="$smoke/same_device_zero_reference"

test ! -e "$reference"
mkdir -p "$reference"
cp "$selection" "$reference/selection.json"
cp "$smoke/preregistration.json" "$reference/"
cp "$cpl/protocol/preregistration_amendment_r5_same_device_zero_pair.json" "$reference/"
date -Is > "$reference/launched_at.txt"
bash "$resume" "$selection" "$reference" baseline 5 6 0-1 \
  paired_baseline_gpu5_render6 8
date -Is > "$reference/completed_at.txt"
