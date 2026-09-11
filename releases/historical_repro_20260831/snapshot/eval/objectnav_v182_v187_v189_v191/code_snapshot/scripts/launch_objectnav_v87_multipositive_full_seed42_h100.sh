#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
runner="$root/code/scripts/run_train_mtu3d_ptv3_query_memory_v68_h100.sh"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
experiment="${OBJECTNAV_V87_OUTPUT_ROOT:-$runtime/ptv3/objectnav_v87_multipositive_full_seed42_fold0_20260817}"
gpu="${OBJECTNAV_V87_GPU:-1}"
phase1="$experiment/phase1_v77"
phase2="$experiment/phase2_v80"

test -s "$label"
mkdir -p "$phase1" "$phase2"

if [[ ! -s "$phase1/training_report.json" ]]; then
  env \
    OBJECTNAV_V68_FUSION_MODE=objectnav_v77 \
    OBJECTNAV_V68_OUTPUT="$phase1" \
    OBJECTNAV_V68_LABEL="$label" \
    OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE=96 \
    OBJECTNAV_V68_STEPS=12000 \
    OBJECTNAV_V68_SELECTION_INTERVAL=500 \
    OBJECTNAV_V68_BRIDGE_LR=2e-4 \
    OBJECTNAV_V68_GATE_LR=1e-3 \
    OBJECTNAV_V68_RANKING_WEIGHT=0.5 \
    OBJECTNAV_V68_RANKING_MARGIN=0.20 \
    OBJECTNAV_V68_POINT_AUX_WEIGHT=1.0 \
    OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=1.0 \
    OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
    OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION=1 \
    bash "$runner" 42 "$gpu" 0 >"$phase1/launcher.log" 2>&1
fi

"$python" - "$phase1/training_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
if r.get("status") != "phase1_ready":
    raise SystemExit("v87 phase1 is not ready")
if r.get("teacher_label_schemas") != ["nav3r-objectnav-training-teacher/v86"]:
    raise SystemExit("v87 phase1 did not use v86 labels")
if r.get("grounding_label_format") != "mtu3d_multi_positive_decision_then_class_restricted_argmax":
    raise SystemExit("v87 phase1 grounding format drifted")
if r.get("external_fold_evaluated") is not False or r.get("controls_evaluated") is not False:
    raise SystemExit("v87 phase1 leaked external/control evaluation")
PY

test -s "$phase1/best_adapter_v77.pt"
if [[ ! -s "$phase2/training_report.json" ]]; then
  set +e
  env \
    OBJECTNAV_V68_FUSION_MODE=objectnav_v80 \
    OBJECTNAV_V68_OUTPUT="$phase2" \
    OBJECTNAV_V68_LABEL="$label" \
    OBJECTNAV_V68_MAX_DECISIONS_PER_SCENE=96 \
    OBJECTNAV_V68_STEPS=6000 \
    OBJECTNAV_V68_SELECTION_INTERVAL=250 \
    OBJECTNAV_V68_BRIDGE_LR=5e-3 \
    OBJECTNAV_V68_GATE_LR=5e-4 \
    OBJECTNAV_V68_RANKING_WEIGHT=1.0 \
    OBJECTNAV_V68_RANKING_MARGIN=0.20 \
    OBJECTNAV_V68_POINT_AUX_WEIGHT=0 \
    OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=0 \
    OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
    OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
    OBJECTNAV_V68_INITIAL_POINT_MEMORY_ADAPTER="$phase1/best_adapter_v77.pt" \
    OBJECTNAV_V68_INITIAL_POINT_MEMORY_REPORT="$phase1/training_report.json" \
    bash "$runner" 42 "$gpu" 0 >"$phase2/launcher.log" 2>&1
  phase2_rc=$?
  set -e
  printf '%s\n' "$phase2_rc" >"$experiment/phase2_exit_code.txt"
fi
