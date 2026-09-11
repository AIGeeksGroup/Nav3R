#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
label="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
stage2="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"

for file in "$label" "$stage2"; do test -s "$file"; done

launch_candidate() {
  local rank="$1" seed="$2" gpu="$3"
  local output="$runtime/ptv3/objectnav_v127_taskalign_positive_mass_rank${rank}_ovon_seed${seed}_20260818"
  mkdir -p "$output"
  if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
    printf 'v127 rank %s already running as pid %s\n' "$rank" "$(<"$output/pid")"
    return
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
      --seed "$seed" \
      --steps 6000 \
      --selection-interval 1000 \
      --selection-scene-count 29 \
      --maximum-decisions-per-scene 96 \
      --gradient-accumulation-rows 8 \
      --rank "$rank" \
      --adapter-variant v123_decoupled \
      --positive-set-objective probability_mass \
      --adapter-lr 1e-3 \
      --gate-lr 2e-3 \
      --raw-aux-weight 0.25 \
      --device cuda:0
  ) >"$output/run.log" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" >"$output/pid"
  printf 'launched v127 positive-mass rank %s on GPU %s as pid %s\n' \
    "$rank" "$gpu" "$pid"
}

requested_ranks="${OBJECTNAV_V127_RANKS:-64 128}"
for rank in $requested_ranks; do
  case "$rank" in
    64) launch_candidate 64 "${OBJECTNAV_V127_SEED64:-20260824}" "${OBJECTNAV_V127_GPU64:-3}" ;;
    128) launch_candidate 128 "${OBJECTNAV_V127_SEED128:-20260825}" "${OBJECTNAV_V127_GPU128:-5}" ;;
    *) printf 'unsupported v127 rank: %s\n' "$rank" >&2; exit 2 ;;
  esac
done
