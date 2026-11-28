#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-6}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker_root="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed${seed}_20260818"
shared_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V139_OUTPUT:-$runtime/ptv3/objectnav_v139_v132_internal_v107_seed${seed}_20260818}"

for file in \
  "$label" \
  "$ranker_root/best_point_ranker.pt" \
  "$ranker_root/training_report.json" \
  "$shared_root/best_objectnav_task_adapter.pt" \
  "$shared_root/training_report.json"; do
  test -s "$file"
done

"$python" - "$ranker_root/training_report.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("schema") != "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102":
    raise SystemExit("v139 source ranker report schema drifted")
if report.get("status") != "complete":
    raise SystemExit("v139 source ranker is incomplete")
if report.get("ranker_variant") != "v107_max_type_hierarchical":
    raise SystemExit("v139 source is not v107")
if report.get("positive_set_objective") != "probability_mass":
    raise SystemExit("v139 source objective drifted")
if report.get("formal_hm3d_validation_touched") is not False:
    raise SystemExit("v139 source touched formal HM3D validation")
selection = report.get("best_selection") or {}
gate = selection.get("strict_information_gate") or {}
if gate.get("passed") is not True:
    raise SystemExit("v139 source failed its frozen information gate")
conditions = selection.get("conditions") or {}
correct = conditions.get("correct") or {}
required = {
    "semantic_shuffle": 0.01,
    "coordinate_shuffle": 0.01,
    "ptv3_backbone_zero": 0.03,
}
for name, margin in required.items():
    control = conditions.get(name) or {}
    if float(correct.get("top1_accuracy", -1)) - float(control.get("top1_accuracy", 1)) < margin:
        raise SystemExit(f"v139 source failed {name} specificity")
PY

mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
exec "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$ranker_root/best_point_ranker.pt" \
  --point-ranker-report "$ranker_root/training_report.json" \
  --fusion-mode objectnav_v139 \
  --shared-task-adapter "$shared_root/best_objectnav_task_adapter.pt" \
  --shared-task-report "$shared_root/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps "${OBJECTNAV_V139_STEPS:-1500}" \
  --selection-interval "${OBJECTNAV_V139_SELECTION_INTERVAL:-250}" \
  --selection-scene-count 29 \
  --fold-count 1 \
  --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate "${OBJECTNAV_V139_BRIDGE_LR:-2e-4}" \
  --gate-learning-rate "${OBJECTNAV_V139_GATE_LR:-1e-3}" \
  --ranking-weight 0.5 \
  --ranking-margin 0.20 \
  --point-aux-weight 0 \
  --semantic-aux-weight 0 \
  --ground-loss-weight 1.0 \
  --decision-loss-weight 1.0 \
  --checkpoint-selection loss \
  --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps "${OBJECTNAV_V139_RAW_GATE_WARMUP_STEPS:-256}" \
  --device cuda:0
