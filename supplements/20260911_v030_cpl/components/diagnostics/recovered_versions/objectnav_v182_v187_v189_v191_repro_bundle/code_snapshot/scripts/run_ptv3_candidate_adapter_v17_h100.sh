#!/usr/bin/env bash
set -euo pipefail

# Frozen MTU3D + frozen Sonata/PTv3.  Only the global-grounding and
# candidate-local spatial adapters, their projectors, and fusion gates train.
PHYSBENCH_ROOT="${PHYSBENCH_ROOT:?PHYSBENCH_ROOT is required}"
GPU_INDEX="${CANDIDATE_ADAPTER_GPU:?CANDIDATE_ADAPTER_GPU is required}"
SEED="${CANDIDATE_ADAPTER_SEED:?CANDIDATE_ADAPTER_SEED is required}"
RUN_NAME="${CANDIDATE_ADAPTER_RUN_NAME:-seed${SEED}}"
STEPS="${CANDIDATE_ADAPTER_STEPS:-2176}"
EVAL_EVERY="${CANDIDATE_ADAPTER_EVAL_EVERY:-544}"
TRAIN_DECISIONS="${CANDIDATE_ADAPTER_TRAIN_DECISIONS:-128}"
SELECTION_DECISIONS="${CANDIDATE_ADAPTER_SELECTION_DECISIONS:-32}"
CALIBRATION_DECISIONS="${CANDIDATE_ADAPTER_CALIBRATION_DECISIONS:-32}"
VALIDATION_DECISIONS="${CANDIDATE_ADAPTER_VALIDATION_DECISIONS:-64}"
VALIDATION_OFFSET="${CANDIDATE_ADAPTER_VALIDATION_OFFSET:-256}"
CODE_ROOT="${PHYSBENCH_ROOT}/code"
RUNTIME_ROOT="${PHYSBENCH_ROOT}/runtime"
PYTHON="${RUNTIME_ROOT}/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
OUTPUT_ROOT="${RUNTIME_ROOT}/ptv3/candidate_adapter_v17/${RUN_NAME}"
RESULT="${OUTPUT_ROOT}/result.json"
LOCK_DIR="${OUTPUT_ROOT}.lock"

case "${GPU_INDEX}" in
  4|5|6|7) ;;
  *) echo "candidate_adapter_requires_prechecked_free_gpu_4_to_7"; exit 2 ;;
esac
case "${SEED}" in
  42|123|777) ;;
  *) echo "candidate_adapter_seed_must_be_42_123_or_777"; exit 2 ;;
esac
case "${RUN_NAME}" in
  *[!a-zA-Z0-9_.-]*) echo "invalid_candidate_adapter_run_name"; exit 2 ;;
esac

if [[ -s "${RESULT}" ]]; then
  echo "candidate_adapter_already_complete:seed${SEED}"
  exit 0
fi
mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "candidate_adapter_already_running:seed${SEED}"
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
  --adapter-lr 3e-4 \
  --gate-lr 1e-3 \
  --initial-fusion-scale 0.10 \
  --raw-fused-aux-loss-weight 1.0 \
  --ground-listwise-loss-weight 0.25 \
  --ground-bce-loss-weight 1.0 \
  --decision-loss-weight 1.0 \
  --point-token-count 256 \
  --spatial-residual-token-count 1024 \
  --global-semantic-bottleneck-size 64 \
  --enable-spatial-residual \
  --enable-global-semantic-residual \
  --spatial-decision-residual-only \
  --disable-point-memory-append \
  --local-spatial-decision-only \
  --output-dir "${OUTPUT_ROOT}"

"${PYTHON}" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="passed"; assert r["spatial_residual_enabled"] and r["global_semantic_residual_enabled"]; assert r["spatial_decision_residual_only"] and r["local_spatial_decision_only"]; assert not r["point_memory_append_enabled"]; assert not r["frozen_gradient_seen"]; assert r["navigation_parameters_bitwise_unchanged"] and r["sonata_backbone_parameters_bitwise_unchanged"]' "${RESULT}"
echo "candidate_adapter_complete:seed${SEED}"
