#!/usr/bin/env bash
set -euo pipefail

POLICY="${1:?usage: run_one_shard.sh POLICY SEED GPU INDICES}"
SEED="${2:?missing seed: 42, 123, or 777}"
GPU="${3:?missing CUDA device id}"
INDICES="${4:-0,1}"

case "${POLICY}" in
  mtu3d_baseline) GROUP=baseline ;;
  nav3r_zplusm_mtu3d) GROUP="nav_seed${SEED}" ;;
  *) printf 'invalid policy: %s\n' "${POLICY}" >&2; exit 2 ;;
esac
case "${SEED}" in 42|123|777) ;; *) printf 'invalid seed: %s\n' "${SEED}" >&2; exit 2 ;; esac

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${NAV3R_REPO_ROOT:-$(cd "${HERE}/../.." && pwd)}"
RUNTIME="${NAV3R_RUNTIME_ROOT:?set NAV3R_RUNTIME_ROOT to the external runtime directory}"
PROTO="${HERE}/code_snapshot/runtime/physbench_ggf_v16"
SELECTION="${V179_SELECTION:-${HERE}/code_snapshot/experiment/selection_large66_v16_compatible.json}"
EXP_ROOT="${V179_OUTPUT_ROOT:-${RUNTIME}/objectnav_hm3d_v2/v179_reproduction}"

DRIVER="${HABITAT_DRIVER_PYTHON:-${RUNTIME}/physbench_envs/envs/physbench-objectnav-habitat39/bin/python}"
WORKER="${MTU3D_WORKER_PYTHON:-${RUNTIME}/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python}"
DATASET_ROOT="${OBJECTNAV_DATASET_ROOT:-${RUNTIME}/habitat/data/datasets/objectnav_hm3d_v2}"
SCENE_ROOT="${HM3D_SCENE_ROOT:-${RUNTIME}/habitat/data/scene_datasets/hm3d}"

declare -A EXPECTED_ADAPTER_SHA=(
  [42]=8b5900673461ccfdce00413563a983a38da480e1d73979dc33a93aafa96fe707
  [123]=ae602f9747d02f466926df03c0c0b506764c57e2b47d56e0f4ee0b5a52643526
  [777]=886e454edef9a947fa18b426c0197959af79ac62f42e109974e837ad21673e3c
)
EXPECTED_SELECTION_SHA=3b83f0df74191430b0377a139868101ef685ce4b034e919e0f6ab34281a59515

adapter_var="NAV3R_ADAPTER_SEED${SEED}"
ADAPTER="${!adapter_var:-${RUNTIME}/ptv3/official_ovon_world_v10/seed${SEED}/best_adapter.pt}"
selection_sha="$(sha256sum "${SELECTION}" | awk '{print $1}')"
adapter_sha="$(sha256sum "${ADAPTER}" | awk '{print $1}')"
[[ "${selection_sha}" == "${EXPECTED_SELECTION_SHA}" ]] || { printf 'selection SHA mismatch\n' >&2; exit 3; }
[[ "${adapter_sha}" == "${EXPECTED_ADAPTER_SHA[$SEED]}" ]] || { printf 'adapter SHA mismatch for seed %s\n' "${SEED}" >&2; exit 4; }

mkdir -p "${EXP_ROOT}/${GROUP}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${REPO_ROOT}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-${RUNTIME}/physbench_envs/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${RUNTIME}/physbench_envs/torch_home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

exec "${DRIVER}" "${PROTO}/run_mtu3d_objectnav_ggf.py" \
  --root "${REPO_ROOT}" \
  --dataset-root "${DATASET_ROOT}" \
  --scene-root "${SCENE_ROOT}" \
  --split val \
  --selection "${SELECTION}" \
  --output-root "${EXP_ROOT}/${GROUP}" \
  --policy "${POLICY}" \
  --indices "${INDICES}" \
  --episode-count 12 \
  --selection-seed 20260816 \
  --gpu-index 0 \
  --sensor-width 480 --sensor-height 640 --hfov-deg 42 \
  --max-steps 500 \
  --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
  --official-frontier-map-resolution 512 \
  --official-frontier-area-m2 9 \
  --official-visibility-radius-m 3 \
  --official-max-goto-views 6 \
  --zplusm-reconstruction-window 2 \
  --maximum-navmesh-snap-m 0.0001 \
  --decision-interval 0 --observation-window 8 \
  --success-distance 0.10 \
  --move-forward-step 0.25 --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 30 --turn-threshold-deg 16 \
  --video-fps 6 \
  --mtu3d-python "${WORKER}" \
  --worker-script "${PROTO}/mtu3d_objectnav_worker.py" \
  --mtu3d-root "${REPO_ROOT}/third_party/MTU3D" \
  --stage1-checkpoint "${MTU3D_STAGE1_CHECKPOINT:-${RUNTIME}/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin}" \
  --stage2-checkpoint "${MTU3D_STAGE2_CHECKPOINT:-${RUNTIME}/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin}" \
  --sonata-checkpoint "${SONATA_CHECKPOINT:-${RUNTIME}/ptv3/checkpoints/sonata.pth}" \
  --adapter "${ADAPTER}" \
  --fastsam-checkpoint "${FASTSAM_CHECKPOINT:-${RUNTIME}/fastsam/checkpoints/FastSAM-x.pt}" \
  --sonata-source "${SONATA_SOURCE:-${RUNTIME}/ptv3/sonata}" \
  --fastsam-source-parent "${FASTSAM_SOURCE_PARENT:-${REPO_ROOT}/third_party}" \
  --zplusm-weights "${ZPLUSM_WEIGHTS:-${RUNTIME}/zplusm/checkpoints/model.safetensors}" \
  --mvsplat-checkpoint "${MVSPLAT_CHECKPOINT:-${RUNTIME}/mvsplat/checkpoints/re10k.ckpt}" \
  --mvsplat-config "${MVSPLAT_CONFIG:-${RUNTIME}/mvsplat/configs/costvolume_re10k.yaml}" \
  --hf-home "${HF_HOME}" --torch-home "${TORCH_HOME}"
