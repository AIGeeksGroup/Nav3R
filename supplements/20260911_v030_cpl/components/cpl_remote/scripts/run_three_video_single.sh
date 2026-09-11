#!/usr/bin/env bash
# Explicit one-case demonstration, NOT an automatic full-dataset replay.
set -euo pipefail
root="${1:?pass physbench root}"
cpl="${2:?pass CPL protocol directory}"
output="${3:?pass a NEW output directory}"
gpu="${4:-5}"
offset="${5:-1}"
test ! -e "$output"
habitat="$root/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
geometry="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
source="$root/runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export PYTHONPATH="$cpl/code:$root/code"
export HF_HOME="$root/runtime/physbench_envs/hf_home"
export TORCH_HOME="$root/runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
"$habitat" "$cpl/scripts/replay_reconstruction_video.py" capture --root "$root" --code "$cpl/code" \
  --source "$source" --output "$output" --replay-follower --record-offset "$offset"
"$geometry" "$cpl/scripts/replay_reconstruction_video.py" reconstruct --root "$root" --code "$cpl/code" \
  --source "$source" --output "$output" > "$output/reconstruct.log" 2>&1
"$habitat" "$cpl/scripts/audit_replay_three_videos.py" --code "$cpl/code" --output "$output"
"$habitat" "$cpl/scripts/replay_reconstruction_video.py" render --root "$root" --code "$cpl/code" \
  --source "$source" --output "$output" > "$output/cloud_render.log" 2>&1 &
cloud_pid=$!
"$habitat" "$cpl/scripts/render_replay_ego_bev.py" --code "$cpl/code" --output "$output" > "$output/ego_bev_render.log" 2>&1 &
ego_pid=$!
status=0
wait "$cloud_pid" || status=1
wait "$ego_pid" || status=1
test "$status" -eq 0
"$habitat" "$cpl/scripts/validate_three_video_media.py" --output "$output"
sha256sum "$cpl/scripts/replay_reconstruction_video.py" "$cpl/scripts/render_replay_ego_bev.py" \
  "$cpl/scripts/audit_replay_three_videos.py" "$cpl/scripts/validate_three_video_media.py" \
  "$cpl/code/scripts/run_mtu3d_objectnav_ab.py" "$cpl/code/scripts/mtu3d_objectnav_worker.py" \
  > "$output/replay_code_sha256s.txt"
