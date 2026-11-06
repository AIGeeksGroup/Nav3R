#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
output="${OBJECTNAV_V102_OUTPUT:-$runtime/ptv3/objectnav_v102_hierarchical_multipositive_dev_seed42_20260817}"
gpu="${OBJECTNAV_V102_GPU:-7}"
seed="${OBJECTNAV_V102_SEED:-42}"
steps="${OBJECTNAV_V102_STEPS:-3000}"
interval="${OBJECTNAV_V102_SELECTION_INTERVAL:-500}"
gradient_accumulation_rows="${OBJECTNAV_V102_GRADIENT_ACCUMULATION_ROWS:-1}"
learning_rate="${OBJECTNAV_V102_LEARNING_RATE:-3e-4}"
type_weight="${OBJECTNAV_V102_TYPE_DECISION_WEIGHT:-1.0}"
within_weight="${OBJECTNAV_V102_WITHIN_TYPE_WEIGHT:-1.0}"
type_control_weight="${OBJECTNAV_V102_TYPE_CONTROL_WEIGHT:-1.0}"
ranker_variant="${OBJECTNAV_V102_RANKER_VARIANT:-v66_type_hierarchical}"
positive_set_objective="${OBJECTNAV_V102_POSITIVE_SET_OBJECTIVE:-peak}"

test -s "$label"
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"

exec "$python" "$code/scripts/train_ptv3_candidate_token_ranker_v43.py" \
  --project-root "$code" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --selection-scene-count 29 \
  --fold-count 1 \
  --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --steps "$steps" \
  --selection-interval "$interval" \
  --gradient-accumulation-rows "$gradient_accumulation_rows" \
  --learning-rate "$learning_rate" \
  --weight-decay 1e-3 \
  --ranking-margin 0.20 \
  --control-margin 0.10 \
  --ranking-weight 0.5 \
  --control-weight 0.5 \
  --ranker-variant "$ranker_variant" \
  --type-decision-weight "$type_weight" \
  --within-type-weight "$within_weight" \
  --type-control-weight "$type_control_weight" \
  --multi-positive-hierarchical-v102 \
  --positive-set-objective "$positive_set_objective" \
  --rank 64 --heads 4 --device cuda:0
