#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814"
DRIVER_PY="${ROOT}/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
WORKER_PY="${ROOT}/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
FORMAL_BASE="${ROOT}/runtime/objectnav_hm3d_v2/formal_zplusm_vs_mtu3d_initial_scan_v4_20260814"
SELECTION_SOURCE="${FORMAL_BASE}/selection.json"

POLICY="${1:?usage: run_physbench_objectnav_formal.sh POLICY ADAPTER_SEED GPU [INDICES]}"
ADAPTER_SEED="${2:?missing adapter seed}"
PHYSICAL_GPU="${3:?missing physical GPU index}"
INDICES="${4:-}"

case "${POLICY}" in
  mtu3d_baseline|nav3r_zplusm_mtu3d) ;;
  *) echo "invalid policy: ${POLICY}" >&2; exit 2 ;;
esac
case "${ADAPTER_SEED}" in
  42|123|777) ;;
  *) echo "invalid adapter seed: ${ADAPTER_SEED}" >&2; exit 2 ;;
esac

if [[ "${POLICY}" == "mtu3d_baseline" || "${ADAPTER_SEED}" == "42" ]]; then
  FORMAL="${FORMAL_BASE}"
else
  FORMAL="${FORMAL_BASE}/robustness_seed${ADAPTER_SEED}"
fi

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export PYTHONPATH="${ROOT}/code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="${ROOT}/runtime/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${ROOT}/runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${FORMAL}/logs"

ARGS=(
  --root "${ROOT}/code"
  --dataset-root "${ROOT}/runtime/habitat/data/datasets/objectnav_hm3d_v2"
  --scene-root "${ROOT}/runtime/habitat/data/scene_datasets/hm3d"
  --split val
  --selection "${SELECTION_SOURCE}"
  --output-root "${FORMAL}"
  --policy "${POLICY}"
  --episode-count 12
  --selection-seed 20260814
  --gpu-index 0
  --sensor-width 640
  --sensor-height 360
  --hfov-deg 42
  --max-steps 200
  --initial-scan-turns 24
  --initial-scan-turn-degrees 15
  --zplusm-reconstruction-window 2
  --maximum-navmesh-snap-m 0.0001
  --decision-interval 1
  --observation-window 8
  --success-distance 0.10
  --object-stop-distance 0.75
  --turn-threshold-deg 15
  --forward-clearance 0.35
  --video-fps 6
  --mtu3d-python "${WORKER_PY}"
  --worker-script "${ROOT}/code/scripts/mtu3d_objectnav_worker.py"
  --mtu3d-root "${ROOT}/code/third_party/MTU3D"
  --stage1-checkpoint "${ROOT}/runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin"
  --stage2-checkpoint "${ROOT}/runtime/mtu3d/checkpoints/stage2-pretrain-all/pytorch_model.bin"
  --sonata-checkpoint "${ROOT}/runtime/ptv3/checkpoints/sonata.pth"
  --adapter "${ROOT}/runtime/ptv3/adapters/seed${ADAPTER_SEED}/best_adapter.pt"
  --fastsam-checkpoint "${ROOT}/runtime/fastsam/checkpoints/FastSAM-x.pt"
  --sonata-source "${ROOT}/runtime/ptv3/sonata"
  --fastsam-source-parent "${ROOT}/code/third_party"
  --zplusm-weights "${ROOT}/runtime/zplusm/checkpoints/model.safetensors"
  --mvsplat-checkpoint "${ROOT}/runtime/mvsplat/checkpoints/re10k.ckpt"
  --mvsplat-config "${ROOT}/runtime/mvsplat/configs/costvolume_re10k.yaml"
  --hf-home "${HF_HOME}"
  --torch-home "${TORCH_HOME}"
)

if [[ -n "${INDICES}" ]]; then
  ARGS+=(--indices "${INDICES}")
fi

exec "${DRIVER_PY}" "${ROOT}/code/scripts/run_mtu3d_objectnav_ab.py" "${ARGS[@]}"
