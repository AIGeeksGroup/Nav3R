#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
source="$runtime/ptv3/objectnav_v99i_exact_raw_scorer_probe501_seed42_fold0_20260817"
runner="$root/code/scripts/run_train_mtu3d_ptv3_query_memory_v68_h100.sh"
output="${OBJECTNAV_V100_OUTPUT:-$runtime/ptv3/objectnav_v100_frozen_v99h_scorer_gate_diag1000_seed42_fold0_20260817}"
gpu="${OBJECTNAV_V100_GPU:-4}"

test -s "$label"
test -s "$source/best_raw_scorer_v99.pt"
test -s "$source/training_report.json"
mkdir -p "$output"

env \
  OBJECTNAV_V68_FUSION_MODE=objectnav_v100 \
  OBJECTNAV_V68_OUTPUT="$output" \
  OBJECTNAV_V68_LABEL="$label" \
  OBJECTNAV_V68_INITIAL_POINT_MEMORY_ADAPTER="$source/best_raw_scorer_v99.pt" \
  OBJECTNAV_V68_INITIAL_POINT_MEMORY_REPORT="$source/training_report.json" \
  OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE=96 \
  OBJECTNAV_V68_STEPS=1000 \
  OBJECTNAV_V68_SELECTION_INTERVAL=250 \
  OBJECTNAV_V68_BRIDGE_LR=1e-3 \
  OBJECTNAV_V68_GATE_LR=1e-3 \
  OBJECTNAV_V68_RANKING_WEIGHT=0 \
  OBJECTNAV_V68_POINT_AUX_WEIGHT=0 \
  OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=0 \
  OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
  OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
  OBJECTNAV_V68_MULTI_POSITIVE_GROUND_LOSS=max_listwise \
  OBJECTNAV_V68_RAW_GATE_WARMUP_STEPS=0 \
  OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
  OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION=1 \
  bash "$runner" 42 "$gpu" 0 >"$output/launcher.log" 2>&1
