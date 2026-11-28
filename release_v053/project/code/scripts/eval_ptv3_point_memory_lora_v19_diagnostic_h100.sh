#!/usr/bin/env bash
set -euo pipefail

PHYSBENCH_ROOT="${PHYSBENCH_ROOT:?PHYSBENCH_ROOT is required}"
GPU_INDEX="${POINT_MEMORY_GPU:?POINT_MEMORY_GPU is required}"
MODE="${POINT_MEMORY_ABLATION:?POINT_MEMORY_ABLATION is required}"
RUN_NAME="${POINT_MEMORY_RUN_NAME:-seed42_${MODE}}"
CODE_ROOT="$PHYSBENCH_ROOT/code"
RUNTIME_ROOT="$PHYSBENCH_ROOT/runtime"
PYTHON="$RUNTIME_ROOT/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
ADAPTER="${POINT_MEMORY_ADAPTER:-$RUNTIME_ROOT/ptv3/point_memory_lora_v18/seed42/best_adapter.pt}"
SPLIT_AUDIT="$RUNTIME_ROOT/ptv3/point_memory_lora_v19_audit/frozen_split_identity.json"
OUTPUT="$RUNTIME_ROOT/ptv3/point_memory_lora_v19_diagnostic/$RUN_NAME"

case "$GPU_INDEX" in 0|1|2|3|4|5|6|7) ;; *) exit 2 ;; esac
case "$MODE" in full|no_point_signal|shuffled_positions|wrong_scene_point_memory|no_confidence|geometry_only) ;; *) exit 2 ;; esac
case "$RUN_NAME" in *[!a-zA-Z0-9_.-]*) exit 2 ;; esac
if [[ -s "$OUTPUT/result.json" ]]; then
  echo "point_memory_v19_diagnostic_already_complete:$RUN_NAME"
  exit 0
fi
mkdir -p "$OUTPUT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PATH="$RUNTIME_ROOT/physbench_envs/envs/physbench-objectnav-mtu3d/bin:$PATH"
export LD_LIBRARY_PATH="$RUNTIME_ROOT/physbench_envs/envs/physbench-objectnav-mtu3d/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$RUNTIME_ROOT/physbench_envs/hf_home"
export TORCH_HOME="$RUNTIME_ROOT/physbench_envs/torch_home"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$CODE_ROOT"

"$PYTHON" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
  --project-root "$CODE_ROOT" \
  --mtu3d-root "$CODE_ROOT/third_party/MTU3D" \
  --checkpoint "$RUNTIME_ROOT/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$RUNTIME_ROOT/ptv3/checkpoints/sonata.pth" \
  --tokenizer "$RUNTIME_ROOT/ptv3/tokenizers/clip-vit-large-patch14" \
  --alignment-manifest "$RUNTIME_ROOT/ptv3/alignment_manifest_17train_5val_final.json" \
  --split-identity-audit "$SPLIT_AUDIT" \
  --reconstruction-root "$RUNTIME_ROOT/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train" \
  --validation-reconstruction-root "$RUNTIME_ROOT/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train" \
  --bridge-architecture independent_point_memory_lora \
  --point-memory-lora-rank 8 --point-memory-lora-alpha 8 \
  --stage2-coordinate-frame official_world \
  --steps 0 --eval-every 544 \
  --train-decisions-per-scene 128 \
  --selection-decisions-per-scene 32 \
  --checkpoint-selection-objective loss_then_accuracy \
  --validation-decisions 64 --validation-decision-offset 256 \
  --seed 42 --adapter-lr 2e-4 --gate-lr 1e-3 \
  --initial-fusion-scale 0.10 \
  --raw-fused-aux-loss-weight 1.0 \
  --ground-listwise-loss-weight 0.25 \
  --ground-bce-loss-weight 1.0 --decision-loss-weight 1.0 \
  --point-token-count 256 --point-ablation "$MODE" \
  --load-adapter "$ADAPTER" --output-dir "$OUTPUT"

"$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="passed"; assert d["split_identity_audit"]["joint_stratification"]; c=d["decision_split_audit"]["aggregate_class_counts"]["validation"]; assert c["object"]>0 and c["frontier"]>0; assert d["point_cache_binding_audit"]["all_original_cache_fingerprints_unique"]; assert all(x["active_cache_exactly_matches_declared_source"] for x in d["point_cache_binding_audit"]["bindings"]) if d["point_ablation"] in ("full","wrong_scene_point_memory") else True; assert d["navigation_parameters_bitwise_unchanged"] and d["sonata_backbone_parameters_bitwise_unchanged"]' "$OUTPUT/result.json"
echo "point_memory_v19_diagnostic_complete:$MODE"
