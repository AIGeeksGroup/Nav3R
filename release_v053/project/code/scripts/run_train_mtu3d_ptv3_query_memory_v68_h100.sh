#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-7}"
fold="${3:-0}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V68_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817}"
label="${OBJECTNAV_V68_LABEL:-$capture/teacher_labels_complete600.jsonl}"
output="${OBJECTNAV_V68_OUTPUT:-$runtime/ptv3/objectnav_v68_query_memory_seed${seed}_fold${fold}_20260817}"
steps="${OBJECTNAV_V68_STEPS:-250}"
interval="${OBJECTNAV_V68_SELECTION_INTERVAL:-125}"
max_decisions="${OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE:-5}"
fold_count="${OBJECTNAV_V68_FOLD_COUNT:-5}"
selection_scenes="${OBJECTNAV_V68_SELECTION_SCENE_COUNT:-29}"
bridge_lr="${OBJECTNAV_V68_BRIDGE_LR:-2e-4}"
gate_lr="${OBJECTNAV_V68_GATE_LR:-1e-3}"
ranking_weight="${OBJECTNAV_V68_RANKING_WEIGHT:-0.5}"
ranking_margin="${OBJECTNAV_V68_RANKING_MARGIN:-0.20}"
fusion_mode="${OBJECTNAV_V68_FUSION_MODE:-objectnav_v68}"
point_aux_weight="${OBJECTNAV_V68_POINT_AUX_WEIGHT:-1.0}"
semantic_aux_weight="${OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT:-1.0}"
ground_loss_weight="${OBJECTNAV_V68_GROUND_LOSS_WEIGHT:-1.0}"
decision_loss_weight="${OBJECTNAV_V68_DECISION_LOSS_WEIGHT:-1.0}"
checkpoint_selection="${OBJECTNAV_V68_CHECKPOINT_SELECTION:-loss}"
multi_positive_ground_loss="${OBJECTNAV_V68_MULTI_POSITIVE_GROUND_LOSS:-bce}"
raw_gate_warmup_steps="${OBJECTNAV_V68_RAW_GATE_WARMUP_STEPS:-0}"
initial_adapter="${OBJECTNAV_V68_INITIAL_POINT_MEMORY_ADAPTER:-}"
initial_report="${OBJECTNAV_V68_INITIAL_POINT_MEMORY_REPORT:-}"
shared_task_adapter="${OBJECTNAV_V68_SHARED_TASK_ADAPTER:-}"
shared_task_report="${OBJECTNAV_V68_SHARED_TASK_REPORT:-}"
allow_shared_task_ground_shortfall="${OBJECTNAV_V68_ALLOW_SHARED_TASK_GROUND_SHORTFALL:-0}"
defer_external="${OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION:-0}"

for file in \
  "$label" \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json"; do
  test -s "$file"
done

"$python" - \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"required v68 input audit failed: {path}")
PY

mkdir -p "$output"
extra_args=()
if [[ "$fusion_mode" == "objectnav_v80" || "$fusion_mode" == "objectnav_v100" ]]; then
  test -s "$initial_adapter"
  test -s "$initial_report"
  extra_args+=(
    --initial-point-memory-adapter "$initial_adapter"
    --initial-point-memory-report "$initial_report"
  )
elif [[ -n "$initial_adapter" || -n "$initial_report" ]]; then
  echo "initial point-memory files are accepted only by objectnav_v80/v100" >&2
  exit 2
fi
if [[ "$defer_external" == "1" ]]; then
  extra_args+=(--defer-external-causal-evaluation)
elif [[ "$defer_external" != "0" ]]; then
  echo "OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION must be 0 or 1" >&2
  exit 2
fi
if [[ -n "$shared_task_adapter" || -n "$shared_task_report" ]]; then
  test -s "$shared_task_adapter"
  test -s "$shared_task_report"
  extra_args+=(
    --shared-task-adapter "$shared_task_adapter"
    --shared-task-report "$shared_task_report"
  )
fi
if [[ "$allow_shared_task_ground_shortfall" == "1" ]]; then
  extra_args+=(--allow-user-approved-shared-task-ground-shortfall)
elif [[ "$allow_shared_task_ground_shortfall" != "0" ]]; then
  echo "OBJECTNAV_V68_ALLOW_SHARED_TASK_GROUND_SHORTFALL must be 0 or 1" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
exec "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --fusion-mode "$fusion_mode" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps "$steps" \
  --selection-interval "$interval" \
  --selection-scene-count "$selection_scenes" \
  --fold-count "$fold_count" \
  --fold-index "$fold" \
  --maximum-decisions-per-scene "$max_decisions" \
  --bridge-learning-rate "$bridge_lr" \
  --gate-learning-rate "$gate_lr" \
  --ranking-weight "$ranking_weight" \
  --ranking-margin "$ranking_margin" \
  --point-aux-weight "$point_aux_weight" \
  --semantic-aux-weight "$semantic_aux_weight" \
  --ground-loss-weight "$ground_loss_weight" \
  --decision-loss-weight "$decision_loss_weight" \
  --checkpoint-selection "$checkpoint_selection" \
  --multi-positive-ground-loss "$multi_positive_ground_loss" \
  --raw-gate-warmup-steps "$raw_gate_warmup_steps" \
  "${extra_args[@]}" \
  --device cuda:0
