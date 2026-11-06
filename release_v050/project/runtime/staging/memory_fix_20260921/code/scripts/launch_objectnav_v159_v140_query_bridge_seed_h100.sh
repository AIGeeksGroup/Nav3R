#!/usr/bin/env bash
set -euo pipefail

# Pre-registered HM3D-train/held-out-train training for the online MTU3D
# query bridge.  The frozen v140 source is admitted only under the explicit
# geometry-specific acceptance recorded by the v159 trainer; its original
# full v140 information gate remains recorded as failed.
seed="${1:-777}"
gpu="${2:-6}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V159_CODE:-$root/runtime/staging/v159_v140_online_bridge_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker_root="$runtime/ptv3/objectnav_v140_geometric_shell_accum8_seed${seed}_20260818"
shared_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V159_OUTPUT:-$runtime/ptv3/objectnav_v159_v140_query_bridge_seed${seed}_20260819}"

case "$seed" in
  42|123|777) ;;
  *) printf 'v159 only accepts preregistered seeds 42, 123, 777\n' >&2; exit 2 ;;
esac

for file in \
  "$label" \
  "$ranker_root/best_point_ranker.pt" \
  "$ranker_root/training_report.json" \
  "$shared_root/best_objectnav_task_adapter.pt" \
  "$shared_root/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"; do
  test -s "$file"
done
test ! -e "$output/training_report.json"
mkdir -p "$output"

"$python" - "$output/preregistration.json" "$seed" "$ranker_root/training_report.json" <<'PY'
import hashlib, json, pathlib, sys
path = pathlib.Path(sys.argv[1])
source = pathlib.Path(sys.argv[3])
report = json.loads(source.read_text(encoding="utf-8"))
strict = ((report.get("best_selection") or {}).get("strict_information_gate") or {})
payload = {
    "schema": "nav3r-objectnav-v159-train-heldout-preregistration/v1",
    "seed": int(sys.argv[2]),
    "data_role": "official_hm3d_train_and_scene_disjoint_heldout_train_only",
    "formal_hm3d_validation_touched": False,
    "checkpoint_selection": "correct_cloud_loss_only",
    "controls_used_for_training": False,
    "controls_used_for_checkpoint_selection": False,
    "controls_opened_only_after_checkpoint_freeze": True,
    "controls_opened": [
        "candidate_binding_shuffle", "wrong_scene_1", "wrong_scene_2",
        "wrong_scene_3", "ptv3_backbone_zero", "semantic_zero",
        "coordinate_shuffle", "semantic_shuffle",
    ],
    "frozen_v140_source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "frozen_v140_original_strict_gate_passed": bool(strict.get("passed", False)),
    "user_approved_geometry_specific_source_acceptance": True,
    "architecture": {
        "insertion": "after_zero_based_layer2_before_layer4",
        "combined_candidate_context": "independent_rank32_bias_free_bridge",
        "geometric_candidate_context": "independent_rank32_bias_free_bridge",
        "per_candidate_features_preserved": True,
        "global_pooling": False,
        "mtu3d_frozen": True,
        "ptv3_and_v140_frozen": True,
    },
    "steps": 1500,
    "selection_interval": 250,
    "selection_scene_count": 29,
    "maximum_decisions_per_scene": 96,
    "bridge_learning_rate": 2e-4,
    "gate_learning_rate": 1e-3,
    "strict_gate": "trainer_strict_bridge_gate_all_true",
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
  --fusion-mode objectnav_v159 \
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
  --raw-gate-warmup-steps 25 \
  --device cuda:0
