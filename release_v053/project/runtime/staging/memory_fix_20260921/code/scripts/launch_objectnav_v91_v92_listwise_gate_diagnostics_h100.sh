#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
runner="$root/code/scripts/run_train_mtu3d_ptv3_query_memory_v68_h100.sh"

run_lane() {
  local output="$1"
  local gpu="$2"
  local gate_lr="$3"
  mkdir -p "$output"
  env \
    OBJECTNAV_V68_FUSION_MODE=objectnav_v77 \
    OBJECTNAV_V68_OUTPUT="$output" \
    OBJECTNAV_V68_LABEL="$label" \
    OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE=96 \
    OBJECTNAV_V68_STEPS=2000 \
    OBJECTNAV_V68_SELECTION_INTERVAL=500 \
    OBJECTNAV_V68_BRIDGE_LR=2e-4 \
    OBJECTNAV_V68_GATE_LR="$gate_lr" \
    OBJECTNAV_V68_RANKING_WEIGHT=0 \
    OBJECTNAV_V68_RANKING_MARGIN=0.20 \
    OBJECTNAV_V68_POINT_AUX_WEIGHT=0 \
    OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=0 \
    OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_MULTI_POSITIVE_GROUND_LOSS=listwise \
    OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
    OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION=1 \
    bash "$runner" 42 "$gpu" 0 >"$output/launcher.log" 2>&1
}

test -s "$label"
fast="$runtime/ptv3/objectnav_v91_multipositive_listwise_pure_gate1e3_diag2000_seed42_fold0_20260817"
slow="$runtime/ptv3/objectnav_v92_multipositive_listwise_pure_gate1e4_diag2000_seed42_fold0_20260817"
run_lane "$fast" 1 1e-3 &
fast_pid=$!
run_lane "$slow" 2 1e-4 &
slow_pid=$!
wait "$fast_pid"
fast_rc=$?
wait "$slow_pid"
slow_rc=$?
printf 'v91\t%s\nv92\t%s\n' "$fast_rc" "$slow_rc"
