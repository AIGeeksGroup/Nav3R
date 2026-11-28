#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-3}"
fold="${3:-0}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${VLNCE_V61_CAPTURE_ROOT:-$runtime/vlnce/nav3r_v61_instruction_fusion_20260817/train_capture}"
output_root="${VLNCE_V59_RANKER_ROOT:-$runtime/ptv3/vlnce_v59_instruction_ranker_oof5_three_seed_20260817}"
output="$output_root/seed${seed}/fold${fold}"
label="$capture/teacher_labels_complete180.jsonl"
fold_count="${VLNCE_V59_FOLD_COUNT:-5}"
selection_scenes="${VLNCE_V59_SELECTION_SCENE_COUNT:-12}"

for file in "$label" "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete180.json"; do
  test -s "$file"
done
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"
exec "$python" "$code/scripts/train_ptv3_candidate_token_ranker_v43.py" \
  --project-root "$code" --label "$label" --output-dir "$output" \
  --seed "$seed" --selection-scene-count "$selection_scenes" \
  --fold-count "$fold_count" --fold-index "$fold" \
  --maximum-decisions-per-scene "${VLNCE_V59_MAX_DECISIONS_PER_SCENE:-50}" \
  --steps "${VLNCE_V59_STEPS:-3000}" --selection-interval 250 \
  --learning-rate 3e-4 --ranking-margin 0.20 --control-margin 0.10 \
  --ranking-weight 0.5 --control-weight 0.5 --rank 64 --heads 4 \
  --goal-mode frozen_mtu3d_prompt --goal-token-dim 768 --device cuda:0
