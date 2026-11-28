#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
runner="$code/scripts/run_train_mtu3d_ptv3_query_memory_v68_h100.sh"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
shared_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V138_OUTPUT:-$runtime/ptv3/objectnav_v138_v132_internal_v77_dev_seed42_20260818}"
gpu="${OBJECTNAV_V138_GPU:-6}"

for file in \
  "$runner" \
  "$label" \
  "$shared_root/best_objectnav_task_adapter.pt" \
  "$shared_root/training_report.json"; do
  test -s "$file"
done

mkdir -p "$output"
if [[ -s "$output/pid" ]] && kill -0 "$(<"$output/pid")" 2>/dev/null; then
  printf 'v138 already running as pid %s\n' "$(<"$output/pid")"
  exit 0
fi

(
  export OBJECTNAV_V68_CAPTURE_ROOT="$capture"
  export OBJECTNAV_V68_LABEL="$label"
  export OBJECTNAV_V68_OUTPUT="$output"
  export OBJECTNAV_V68_FUSION_MODE=objectnav_v77
  export OBJECTNAV_V68_FOLD_COUNT=1
  export OBJECTNAV_V68_SELECTION_SCENE_COUNT=29
  export OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE=96
  export OBJECTNAV_V68_STEPS="${OBJECTNAV_V138_STEPS:-1500}"
  export OBJECTNAV_V68_SELECTION_INTERVAL="${OBJECTNAV_V138_SELECTION_INTERVAL:-250}"
  export OBJECTNAV_V68_BRIDGE_LR="${OBJECTNAV_V138_BRIDGE_LR:-2e-4}"
  export OBJECTNAV_V68_GATE_LR="${OBJECTNAV_V138_GATE_LR:-1e-3}"
  export OBJECTNAV_V68_RANKING_WEIGHT=0.5
  export OBJECTNAV_V68_RANKING_MARGIN=0.20
  export OBJECTNAV_V68_POINT_AUX_WEIGHT=1.0
  export OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=1.0
  export OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0
  export OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0
  export OBJECTNAV_V68_CHECKPOINT_SELECTION=loss
  export OBJECTNAV_V68_MULTI_POSITIVE_GROUND_LOSS=listwise
  export OBJECTNAV_V68_RAW_GATE_WARMUP_STEPS="${OBJECTNAV_V138_RAW_GATE_WARMUP_STEPS:-256}"
  export OBJECTNAV_V68_SHARED_TASK_ADAPTER="$shared_root/best_objectnav_task_adapter.pt"
  export OBJECTNAV_V68_SHARED_TASK_REPORT="$shared_root/training_report.json"
  export OBJECTNAV_V68_ALLOW_SHARED_TASK_GROUND_SHORTFALL=1
  exec bash "$runner" 42 "$gpu" 0
) >"$output/run.log" 2>&1 < /dev/null &

pid=$!
printf '%s\n' "$pid" >"$output/pid"
printf 'launched v138 v132+internal-v77 seed42 dev on GPU %s as pid %s\n' \
  "$gpu" "$pid"
