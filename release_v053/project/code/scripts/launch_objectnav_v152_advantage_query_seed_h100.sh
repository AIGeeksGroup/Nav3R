#!/usr/bin/env bash
set -euo pipefail

# Train/development candidate only.  Every row is from official HM3D train;
# checkpoint selection sees correct clouds only.  Matched interventions are
# opened once, after the selected checkpoint has been restored, on the
# scene-disjoint held-out HM3D-train split.  No HM3D val/final episode is read.
seed="${1:-777}"
gpu="${2:-6}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker_root="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed${seed}_20260818"
shared_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V152_OUTPUT:-$runtime/ptv3/objectnav_v152_advantage_query_seed${seed}_20260818}"

for file in \
  "$label" \
  "$ranker_root/best_point_ranker.pt" \
  "$ranker_root/training_report.json" \
  "$shared_root/best_objectnav_task_adapter.pt" \
  "$shared_root/training_report.json"; do
  test -s "$file"
done

# The source v107 probe must contain real frozen PTv3 information and be
# official-train-only.  v152 is specifically allowed to start from a source
# whose coordinate/semantic specificity is weak, because its predeclared
# train-only hard-negative objective must remediate that weakness.  The weak
# source is recorded, never relabelled as passing.
"$python" - "$ranker_root/training_report.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("schema") != "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102":
    raise SystemExit("v152 source ranker report schema drifted")
if report.get("status") != "complete":
    raise SystemExit("v152 source ranker is incomplete")
if report.get("ranker_variant") != "v107_max_type_hierarchical":
    raise SystemExit("v152 source is not the v107 max-type ranker")
if report.get("positive_set_objective") != "probability_mass":
    raise SystemExit("v152 source objective drifted")
if report.get("official_hm3d_train_only") is not True:
    raise SystemExit("v152 source is not official-HM3D-train-only")
if report.get("formal_hm3d_validation_touched") is not False:
    raise SystemExit("v152 source touched formal HM3D validation")
gate = ((report.get("best_selection") or {}).get("strict_information_gate") or {})
if gate.get("passed") is not True:
    raise SystemExit("v152 source lacks frozen PTv3 information")
PY

mkdir -p "$output"
"$python" - "$output/preregistration.json" "$seed" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
payload = {
    "schema": "nav3r-objectnav-v152-train-heldout-preregistration/v1",
    "seed": int(sys.argv[2]),
    "data_role": "official_hm3d_train_and_scene_disjoint_heldout_train_only",
    "formal_hm3d_validation_touched": False,
    "checkpoint_selection": "correct_cloud_loss_only",
    "controls_used_for_checkpoint_selection": False,
    "controls_opened": [
        "candidate_binding_shuffle", "wrong_scene_1", "wrong_scene_2",
        "wrong_scene_3", "ptv3_backbone_zero", "semantic_zero",
        "coordinate_shuffle", "semantic_shuffle",
    ],
    "controls_opened_only_after_checkpoint_freeze": True,
    "steps": 1500,
    "selection_interval": 250,
    "maximum_decisions_per_scene": 96,
    "selection_scene_count": 29,
    "bridge_learning_rate": 2e-4,
    "gate_learning_rate": 1e-3,
    "causal_hard_negative_weight": 1.0,
    "control_abstention_weight": 2.0,
    "harmful_override_weight": 4.0,
    "causal_hard_negative_margin": 0.05,
    "gate": "trainer_strict_bridge_gate_all_true",
}
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

exec "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$ranker_root/best_point_ranker.pt" \
  --point-ranker-report "$ranker_root/training_report.json" \
  --fusion-mode objectnav_v152 \
  --shared-task-adapter "$shared_root/best_objectnav_task_adapter.pt" \
  --shared-task-report "$shared_root/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps 1500 \
  --selection-interval 250 \
  --selection-scene-count 29 \
  --fold-count 1 \
  --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 2e-4 \
  --gate-learning-rate 1e-3 \
  --ranking-weight 0.5 \
  --ranking-margin 0.20 \
  --point-aux-weight 0 \
  --semantic-aux-weight 0 \
  --ground-loss-weight 1.0 \
  --decision-loss-weight 1.0 \
  --checkpoint-selection loss \
  --multi-positive-ground-loss listwise \
  --causal-hard-negative-weight 1.0 \
  --control-abstention-weight 2.0 \
  --harmful-override-weight 4.0 \
  --causal-hard-negative-margin 0.05 \
  --device cuda:0
