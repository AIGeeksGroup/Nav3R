#!/usr/bin/env bash
set -euo pipefail

POLICY="${1:?usage: run_objectnav_ggf_v17.sh POLICY SEED GPU INDICES}"
SEED="${2:?missing seed}"
GPU="${3:?missing gpu}"
INDICES="${4:-0,1}"
case "$POLICY" in
  mtu3d_baseline) NAME=baseline ;;
  nav3r_zplusm_mtu3d) NAME="nav_seed${SEED}" ;;
  *) printf 'invalid policy: %s\n' "$POLICY" >&2; exit 2 ;;
esac
case "$SEED" in 42|123|777) ;; *) printf 'invalid seed\n' >&2; exit 2 ;; esac

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/code"
RUNTIME="$ROOT/runtime"
PROTO="$CODE/eval/objectnav_hm3d_v17"
DRIVER="$RUNTIME/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
WORKER="$RUNTIME/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
EXP="${OBJECTNAV_EXP_ROOT:-$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_candidate_adapter_v17_20260815}"
OUT="$EXP/$NAME"
SELECTION="$EXP/selection.json"

test -s "$SELECTION"
if [[ -n "${EXPECTED_SELECTION_FILE_SHA256:-}" ]]; then
  actual="$(sha256sum "$SELECTION" | awk '{print $1}')"
  if [[ "$actual" != "$EXPECTED_SELECTION_FILE_SHA256" ]]; then
    printf 'selection hash mismatch: expected=%s actual=%s\n' \
      "$EXPECTED_SELECTION_FILE_SHA256" "$actual" >&2
    exit 3
  fi
fi

if [[ "$POLICY" == mtu3d_baseline ]]; then
  ADAPTER="$RUNTIME/ptv3/official_ovon_world_v10/smoke_seed42/best_adapter.pt"
else
  ADAPTER="$RUNTIME/ptv3/candidate_adapter_v17/seed${SEED}/best_adapter.pt"
fi

mkdir -p "$OUT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="$RUNTIME/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$RUNTIME/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

exec "$DRIVER" "$PROTO/run_mtu3d_objectnav_ggf.py" \
  --root "$CODE" \
  --dataset-root "$RUNTIME/habitat/data/datasets/objectnav_hm3d_v2" \
  --scene-root "$RUNTIME/habitat/data/scene_datasets/hm3d" \
  --split val \
  --selection "$SELECTION" \
  --output-root "$OUT" \
  --policy "$POLICY" \
  --indices "$INDICES" \
  --episode-count 12 \
  --selection-seed 20260816 \
  --gpu-index 0 \
  --sensor-width 480 \
  --sensor-height 640 \
  --hfov-deg 42 \
  --max-steps 500 \
  --initial-scan-turns 12 \
  --initial-scan-turn-degrees 30 \
  --official-frontier-map-resolution 512 \
  --official-frontier-area-m2 9 \
  --official-visibility-radius-m 3 \
  --official-max-goto-views 6 \
  --zplusm-reconstruction-window 2 \
  --maximum-navmesh-snap-m 0.0001 \
  --decision-interval 0 \
  --observation-window 8 \
  --success-distance 0.10 \
  --move-forward-step 0.25 \
  --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 30 \
  --turn-threshold-deg 16 \
  --video-fps 6 \
  --mtu3d-python "$WORKER" \
  --worker-script "$PROTO/mtu3d_objectnav_worker.py" \
  --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage1-checkpoint "$RUNTIME/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
  --stage2-checkpoint "$RUNTIME/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$RUNTIME/ptv3/checkpoints/sonata.pth" \
  --adapter "$ADAPTER" \
  --fastsam-checkpoint "$RUNTIME/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$RUNTIME/ptv3/sonata" \
  --fastsam-source-parent "$CODE/third_party" \
  --zplusm-weights "$RUNTIME/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$RUNTIME/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$RUNTIME/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" \
  --torch-home "$TORCH_HOME"
