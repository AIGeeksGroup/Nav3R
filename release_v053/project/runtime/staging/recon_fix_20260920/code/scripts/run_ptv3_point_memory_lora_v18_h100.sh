#!/usr/bin/env bash
set -euo pipefail

# zplusm reconstruction -> frozen Sonata/PTv3 -> independent point memory in
# frozen MTU3D layers 2/3. Only PTv3 output projection, point positional/type
# embeddings, rank-8 Q/K/V/O LoRA, and exact-zero signed gates are trainable.
PHYSBENCH_ROOT="${PHYSBENCH_ROOT:?PHYSBENCH_ROOT is required}"
GPU_INDEX="${POINT_MEMORY_GPU:?POINT_MEMORY_GPU is required}"
SEED="${POINT_MEMORY_SEED:?POINT_MEMORY_SEED is required}"
RUN_NAME="${POINT_MEMORY_RUN_NAME:-seed${SEED}}"
STEPS="${POINT_MEMORY_STEPS:-2176}"
EVAL_EVERY="${POINT_MEMORY_EVAL_EVERY:-544}"
TRAIN_DECISIONS="${POINT_MEMORY_TRAIN_DECISIONS:-128}"
SELECTION_DECISIONS="${POINT_MEMORY_SELECTION_DECISIONS:-32}"
CALIBRATION_DECISIONS="${POINT_MEMORY_CALIBRATION_DECISIONS:-0}"
VALIDATION_DECISIONS="${POINT_MEMORY_VALIDATION_DECISIONS:-64}"
VALIDATION_OFFSET="${POINT_MEMORY_VALIDATION_OFFSET:-256}"
POINT_ABLATION="${POINT_MEMORY_ABLATION:-full}"
CODE_ROOT="${PHYSBENCH_ROOT}/code"
RUNTIME_ROOT="${PHYSBENCH_ROOT}/runtime"
PYTHON="${RUNTIME_ROOT}/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
OUTPUT_ROOT="${RUNTIME_ROOT}/ptv3/point_memory_lora_v18/${RUN_NAME}"
RESULT="${OUTPUT_ROOT}/result.json"
LOCK_DIR="${OUTPUT_ROOT}.lock"

case "${GPU_INDEX}" in
  4|5|6|7) ;;
  *) echo "point_memory_lora_requires_prechecked_free_gpu_4_to_7"; exit 2 ;;
esac
case "${SEED}" in
  42|123|777) ;;
  *) echo "point_memory_lora_seed_must_be_42_123_or_777"; exit 2 ;;
esac
case "${RUN_NAME}" in
  *[!a-zA-Z0-9_.-]*) echo "invalid_point_memory_run_name"; exit 2 ;;
esac
case "${POINT_ABLATION}" in
  full|no_confidence|geometry_only|no_point_signal|shuffled_positions) ;;
  *) echo "invalid_point_memory_ablation"; exit 2 ;;
esac

if [[ -s "${RESULT}" ]]; then
  echo "point_memory_lora_already_complete:${RUN_NAME}"
  exit 0
fi
mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "point_memory_lora_already_running:${RUN_NAME}"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
mkdir -p "${OUTPUT_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export PATH="${RUNTIME_ROOT}/physbench_envs/envs/physbench-objectnav-mtu3d/bin:${PATH}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/physbench_envs/envs/physbench-objectnav-mtu3d/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${RUNTIME_ROOT}/physbench_envs/hf_home"
export TORCH_HOME="${RUNTIME_ROOT}/physbench_envs/torch_home"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "${CODE_ROOT}"

"${PYTHON}" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
  --project-root "${CODE_ROOT}" \
  --mtu3d-root "${CODE_ROOT}/third_party/MTU3D" \
  --checkpoint "${RUNTIME_ROOT}/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "${RUNTIME_ROOT}/ptv3/checkpoints/sonata.pth" \
  --tokenizer "${RUNTIME_ROOT}/ptv3/tokenizers/clip-vit-large-patch14" \
  --alignment-manifest "${RUNTIME_ROOT}/ptv3/alignment_manifest_17train_5val_final.json" \
  --reconstruction-root "${RUNTIME_ROOT}/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train" \
  --validation-reconstruction-root "${RUNTIME_ROOT}/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train" \
  --bridge-architecture independent_point_memory_lora \
  --point-memory-lora-rank 8 \
  --point-memory-lora-alpha 8 \
  --stage2-coordinate-frame official_world \
  --steps "${STEPS}" \
  --eval-every "${EVAL_EVERY}" \
  --train-decisions-per-scene "${TRAIN_DECISIONS}" \
  --selection-decisions-per-scene "${SELECTION_DECISIONS}" \
  --calibration-decisions-per-scene "${CALIBRATION_DECISIONS}" \
  --checkpoint-selection-objective loss_then_accuracy \
  --validation-decisions "${VALIDATION_DECISIONS}" \
  --validation-decision-offset "${VALIDATION_OFFSET}" \
  --seed "${SEED}" \
  --adapter-lr 2e-4 \
  --gate-lr 1e-3 \
  --initial-fusion-scale 0.10 \
  --raw-fused-aux-loss-weight 1.0 \
  --ground-listwise-loss-weight 0.25 \
  --ground-bce-loss-weight 1.0 \
  --decision-loss-weight 1.0 \
  --point-token-count 256 \
  --point-ablation "${POINT_ABLATION}" \
  --output-dir "${OUTPUT_ROOT}"

"${PYTHON}" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="passed"; assert r["bridge_architecture"]=="independent_point_memory_lora"; assert r["step0_exact_baseline_verified"] is True; assert not r["point_memory_append_enabled"]; assert r["independent_point_memory_audit"]["lora_rank"]==8; assert r["independent_point_memory_audit"]["layer_indices"]==[2,3]; assert not r["frozen_gradient_seen"]; assert r["navigation_parameters_bitwise_unchanged"] and r["sonata_backbone_parameters_bitwise_unchanged"]' "${RESULT}"
echo "point_memory_lora_complete:${RUN_NAME}"
