#!/usr/bin/env bash
set -euo pipefail

mode="${1:?usage: run_online_candidate_collector_v26_h100.sh select|run GPU [INDICES] [SHARD] [MAX_STEPS]}"
gpu="${2:-3}"
indices="${3:-0}"
shard="${4:-0}"
max_steps="${5:-500}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
exp="${OBJECTNAV_V26_EXP_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v26_20260816}"
selection="$exp/train_selection30.json"
episode_count="${OBJECTNAV_V26_EPISODE_COUNT:-30}"
selection_candidates_per_category="${OBJECTNAV_V26_SELECTION_CANDIDATES_PER_CATEGORY:-20}"
maximum_episodes_per_scene="${OBJECTNAV_V26_MAXIMUM_EPISODES_PER_SCENE:-1}"
rejection_state_policy="${OBJECTNAV_V26_REJECTION_STATE_POLICY:-reset_recent_pair}"
adapter="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"

mkdir -p "$exp"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="$runtime/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

common=(
  --root "$code"
  --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2"
  --scene-root "$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
  --split train
  --selection "$selection"
  --episode-count "$episode_count"
  --maximum-episodes-per-scene "$maximum_episodes_per_scene"
  --selection-seed 20260816
  --selection-candidates-per-category "$selection_candidates_per_category"
  --gpu-index 0
  --maximum-navmesh-snap-m inf
  --maximum-navmesh-horizontal-snap-m 0.0001
  --navmesh-alignment-audit-m 0.0001
  --maximum-initial-scan-displacement-m 0.0001
  --sensor-width 360
  --sensor-height 640
  --hfov-deg 42
)

if [[ "$mode" == select ]]; then
  mkdir -p "$exp/selection"
  exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \
    "${common[@]}" --output-root "$exp/selection" --selection-only
fi
if [[ "$mode" != run ]]; then
  printf 'invalid mode: %s\n' "$mode" >&2
  exit 2
fi

test -s "$selection"
test -s "$adapter"
out="$exp/shard${shard}"
mkdir -p "$out"
exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \
  "${common[@]}" --output-root "$out" \
  --policy mtu3d_baseline --indices "$indices" \
  --max-steps "$max_steps" \
  --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
  --zplusm-reconstruction-window 2 \
  --zplusm-rejection-state-policy "$rejection_state_policy" \
  --decision-interval 0 --observation-window 8 \
  --success-distance 0.10 --move-forward-step 0.25 \
  --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 30 --turn-threshold-deg 16 \
  --video-fps 6 \
  --capture-training-root "$exp" \
  --teacher-object-distance 1.0 --teacher-candidate-snap 1.0 \
  --mtu3d-python "$worker" \
  --worker-script "$code/scripts/mtu3d_objectnav_worker.py" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --adapter "$adapter" \
  --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$runtime/ptv3/sonata" \
  --fastsam-source-parent "$code/third_party" \
  --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"
