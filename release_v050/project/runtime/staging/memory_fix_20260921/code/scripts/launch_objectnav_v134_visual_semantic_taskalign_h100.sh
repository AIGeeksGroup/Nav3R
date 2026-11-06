#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
label="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
stage2="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
output="$runtime/ptv3/objectnav_v134_visual_semantic_positive_mass_rank64_seed20260827_20260818"
gpu="${OBJECTNAV_V134_GPU:-5}"

for file in "$label" "$stage2"; do test -s "$file"; done
mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'v134 already running as pid %s\n' "$(<"$output/pid")"
  exit 0
fi
(
  export CUDA_VISIBLE_DEVICES="$gpu"
  export PYTHONPATH="$code"
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  exec "$python" "$code/scripts/train_frozen_mtu3d_objectnav_task_adapter_v119.py" \
    --project-root "$code" \
    --mtu3d-root "$code/third_party/MTU3D" \
    --stage2-checkpoint "$stage2" \
    --stage2-checkpoint-profile ovon \
    --label "$label" \
    --output-dir "$output" \
    --seed 20260827 \
    --steps 6000 \
    --selection-interval 1000 \
    --selection-scene-count 29 \
    --maximum-decisions-per-scene 96 \
    --gradient-accumulation-rows 8 \
    --rank 64 \
    --adapter-variant v134_visual_semantic \
    --positive-set-objective probability_mass \
    --adapter-lr 1e-3 \
    --gate-lr 2e-3 \
    --raw-aux-weight 0.25 \
    --device cuda:0
) >"$output/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched v134 visual-semantic task alignment on GPU %s as pid %s\n' \
  "$gpu" "$pid"
