#!/usr/bin/env bash
# Bare-frame phase A: train the v182 candidate-local layer3->4 source against
# the RAW frozen MTU3D baseline (no v132 / no point-free task adapter anywhere).
# Modeled on launch_objectnav_v182_layer34_source_formal_h100.sh.
#
# Required env:  OBJECTNAV_V182B_CAPTURE_ROOT  OBJECTNAV_V182B_SEED
#                OBJECTNAV_V182B_GPU           OBJECTNAV_V182B_OUT (must not exist)
# Optional env:  OBJECTNAV_V182B_LABEL (default $CAPTURE_ROOT/teacher_labels_complete600.jsonl)
#                OBJECTNAV_V182B_SOURCE_STEPS (3000)
# Required env:  OBJECTNAV_V182B_SPLIT_SEED  -- ONE shared value across the formal
#                  seeds (e.g. 20260918) so every seed gets the same selection /
#                  confirmation scenes (the aggregate and the one-shot confirmation
#                  evaluator require identical confirmation scenes)
#                OBJECTNAV_V182B_SELECTION_SCENES (29) OBJECTNAV_V182B_CONFIRMATION_SCENES (0)
#                OBJECTNAV_V182B_MAX_DECISIONS_PER_SCENE (96) OBJECTNAV_V182B_SELECTION_INTERVAL (250)
#                OBJECTNAV_V182B_SCENE_SPLIT_FILE (optional): explicit 3-way scene split JSON
#                  {schema, split_seed_note, training_scenes, selection_scenes, confirmation_scenes}
#                  passed as the launcher-owned --scene-split-file; it REPLACES the seeded
#                  shuffle (SPLIT_SEED stays required but is informational only), its SHA256
#                  and the three scene counts are written to preregistration.json and the
#                  post-gate checks split_protocol.scene_split_file_sha256.
#                OBJECTNAV_V182B_EXTRA_ARGS (recipe flags appended verbatim, word-split;
#                  e.g. "--minimum-decision-index-for-loss 4 --checkpoint-selection v183_simulated_net_rescue")
#                OBJECTNAV_V182B_CODE (default bare_frame_20260918 staging code)
#                OBJECTNAV_V182B_REQUIRE_BEST_STEP_POSITIVE (1; set 0 only for smokes)
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="${OBJECTNAV_V182B_CODE:-$ROOT/runtime/staging/bare_frame_20260918/code}"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
CAPTURE="${OBJECTNAV_V182B_CAPTURE_ROOT:?set OBJECTNAV_V182B_CAPTURE_ROOT}"
LABEL="${OBJECTNAV_V182B_LABEL:-$CAPTURE/teacher_labels_complete600.jsonl}"
SEED="${OBJECTNAV_V182B_SEED:?set OBJECTNAV_V182B_SEED}"
GPU="${OBJECTNAV_V182B_GPU:?set OBJECTNAV_V182B_GPU}"
OUTPUT="${OBJECTNAV_V182B_OUT:?set OBJECTNAV_V182B_OUT}"
STEPS="${OBJECTNAV_V182B_SOURCE_STEPS:-3000}"
SPLIT_SEED="${OBJECTNAV_V182B_SPLIT_SEED:?set OBJECTNAV_V182B_SPLIT_SEED (one shared value across the formal seeds)}"
SELECTION_SCENES="${OBJECTNAV_V182B_SELECTION_SCENES:-29}"
CONFIRMATION_SCENES="${OBJECTNAV_V182B_CONFIRMATION_SCENES:-0}"
MAX_DECISIONS="${OBJECTNAV_V182B_MAX_DECISIONS_PER_SCENE:-96}"
SELECTION_INTERVAL="${OBJECTNAV_V182B_SELECTION_INTERVAL:-250}"
EXTRA_ARGS="${OBJECTNAV_V182B_EXTRA_ARGS:-}"
SPLIT_FILE="${OBJECTNAV_V182B_SCENE_SPLIT_FILE:-}"
SPLIT_FILE_SHA=""
SPLIT_FILE_ARGS=()
if [[ -n "$SPLIT_FILE" ]]; then
  test -s "$SPLIT_FILE"
  SPLIT_FILE_SHA="$(sha256sum "$SPLIT_FILE" | cut -d" " -f1)"
  SPLIT_FILE_ARGS=( --scene-split-file "$SPLIT_FILE" )
fi
REQUIRE_BEST_STEP_POSITIVE="${OBJECTNAV_V182B_REQUIRE_BEST_STEP_POSITIVE:-1}"

test ! -e "$OUTPUT"
test -s "$LABEL"
test -s "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
mkdir -p "$OUTPUT"

# shellcheck disable=SC2206
EXTRA=( $EXTRA_ARGS )
# Recipe flags only: EXTRA_ARGS may not override a launcher-owned flag, so the
# preregistration scalars written below always agree with the effective run.
OWNED=( --project-root --mtu3d-root --stage2-checkpoint --stage2-checkpoint-profile
  --sonata-checkpoint --fusion-mode --initial-point-memory-adapter --initial-point-memory-report
  --label --output-dir --seed --steps --selection-interval --split-seed
  --selection-scene-count --confirmation-scene-count --scene-split-file --fold-count --fold-index
  --maximum-decisions-per-scene --device --shared-task-adapter --shared-task-report
  --defer-external-causal-evaluation )
for tok in ${EXTRA[@]+"${EXTRA[@]}"}; do
  for own in "${OWNED[@]}"; do
    if [[ "$tok" == "$own" || "$tok" == "$own="* ]]; then
      echo "OBJECTNAV_V182B_EXTRA_ARGS may not override launcher-owned flag $own; use the OBJECTNAV_V182B_* env instead" >&2
      exit 2
    fi
  done
done
ARGS=(
  --project-root "$CODE" --mtu3d-root "$CODE/third_party/MTU3D"
  --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
  --stage2-checkpoint-profile ovon
  --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth"
  --fusion-mode objectnav_v182b_source
  --label "$LABEL" --output-dir "$OUTPUT"
  --seed "$SEED" --steps "$STEPS" --selection-interval "$SELECTION_INTERVAL"
  --split-seed "$SPLIT_SEED"
  --selection-scene-count "$SELECTION_SCENES"
  --confirmation-scene-count "$CONFIRMATION_SCENES"
  ${SPLIT_FILE_ARGS[@]+"${SPLIT_FILE_ARGS[@]}"}
  --fold-count 1 --fold-index 0
  --maximum-decisions-per-scene "$MAX_DECISIONS"
  --bridge-learning-rate 0.0001 --gate-learning-rate 0.0005
  --ranking-weight 0.5 --ranking-margin 0.20
  --point-aux-weight 0 --semantic-aux-weight 0
  --ground-loss-weight 1 --decision-loss-weight 1
  --harmful-override-weight 1
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise
  --raw-gate-warmup-steps 0 --defer-external-causal-evaluation
  --device cuda:0
  "${EXTRA[@]}"
)

printf '%s\n' "${ARGS[@]}" > "$OUTPUT/trainer_args.txt"
"$PYTHON" - "$OUTPUT/preregistration.json" "$CODE" "$LABEL" "$CAPTURE" "$SEED" "$STEPS" \
  "$SPLIT_SEED" "$SELECTION_SCENES" "$CONFIRMATION_SCENES" "$MAX_DECISIONS" \
  "$OUTPUT/trainer_args.txt" "$EXTRA_ARGS" "$SPLIT_FILE" <<'PY'
import hashlib,json,pathlib,sys
(target,code,label,capture)=map(pathlib.Path,sys.argv[1:5])
seed,steps,split_seed,sel,conf,maxdec=map(int,sys.argv[5:11])
args=pathlib.Path(sys.argv[11]).read_text().splitlines(); extra=sys.argv[12]
split_file=sys.argv[13]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
files=['scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
       'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
       'scripts/train_ptv3_candidate_token_ranker_v43.py',
       'scripts/launch_objectnav_v182b_source_h100.sh',
       'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
       'nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py',
       'nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py',
       'nav3r/integration/mtu3d_ptv3_candidate_memory_v77.py',
       'nav3r/integration/mtu3d_ptv3_candidate_memory_v76.py',
       'scripts/launch_objectnav_v182b_gate_h100.sh']
split_file_info=None
rule='v182b_seeded_shuffle_sorted_scenes_then_selection_confirmation_training_slices'
if split_file:
 sp=pathlib.Path(split_file); doc=json.loads(sp.read_text())
 split_file_info={'path':str(sp),'sha256':sha(sp),'schema':doc.get('schema'),
  'split_seed_note':doc.get('split_seed_note'),
  'training_scene_count':len(doc['training_scenes']),
  'selection_scene_count':len(doc['selection_scenes']),
  'confirmation_scene_count':len(doc['confirmation_scenes'])}
 if split_file_info['selection_scene_count']!=sel or split_file_info['confirmation_scene_count']!=conf:
  raise SystemExit('OBJECTNAV_V182B_SCENE_SPLIT_FILE counts differ from OBJECTNAV_V182B_SELECTION_SCENES/CONFIRMATION_SCENES')
 rule='explicit_scene_split_file'
payload={
 'schema':'nav3r-objectnav-v182b-bare-source-preregistration/v1',
 'created_before_training_results':True,
 'reference_frame':'bare_mtu3d',
 'baseline_definition':'raw_frozen_mtu3d_logits_from_bare_onpolicy_capture',
 'shared_point_free_task_adapter_v132':'forbidden_everywhere',
 'data':{'split':'official_hm3d_train_only','rollout_policy':'frozen_mtu3d_baseline',
         'collector_point_adapter_sha256':None,'collector_shared_task_adapter_sha256':None,
         'teacher_after_action':True,'capture_root':str(capture),
         'label_path':str(label),'label_sha256':sha(label),
         'scene_partition':{'rule':rule,'scene_split_file':split_file_info,
                            'split_seed_informational_only':bool(split_file),
                            'split_seed':split_seed,'selection_scene_count':sel,
                            'confirmation_scene_count':conf,
                            'split_seed_shared_across_formal_seeds':True,
                            'confirmation_rows_used_for_training_or_selection':False,
                            'confirmation_decision_caches_opened_by_trainer':False},
         'maximum_decisions_per_scene':maxdec,'formal_validation_touched':False},
 'architecture':{'phase':'A_candidate_local_source',
   'frozen':['ZPlusM','PTv3','MTU3D','v182_quality_gate'],
   'trainable':['point_projection','same_source_semantic_key','relative_geometry','shell_attention','rank8_output_lora'],
   'expected_trainable_parameter_count':2934144,
   'candidate_points_max':64,'shells_m':[[0,.5],[.5,1.5],[1.5,3]],
   'insertion':'once_after_mtu3d_layer3_before_layer4','post_logit_residual':False,
   'task_residual_added':False},
 'optimization':{'seed':seed,'steps':steps,
   'recipe_R0_defaults':{'ground_weight':1.0,'decision_weight':1.0,'ranking_weight':.5,
     'baseline_preservation_weight':1.0,'bridge_learning_rate':1e-4,'controls_used':False,
     'selection':'ground_preservation (online_action_rescue_minus_harm_then_accuracy)',
     'step0_eligible_for_selection':False},
   'extra_recipe_args':extra,
   'effective_trainer_argv':args},
 'phase_b_and_controls_deferred':True,
 'code_sha256':{name:sha(code/name) for name in files}}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

export PYTHONPATH="$CODE:$CODE/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8
set +e
"$PYTHON" "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" "${ARGS[@]}" \
  >"$OUTPUT/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi
jq -e --argjson need_pos "$REQUIRE_BEST_STEP_POSITIVE" \
  --argjson split_seed "$SPLIT_SEED" --argjson sel "$SELECTION_SCENES" \
  --argjson conf "$CONFIRMATION_SCENES" --arg split_sha "$SPLIT_FILE_SHA" '
 .schema == "nav3r-mtu3d-ptv3-layer34-candidate-source-training/v182b" and
 .split_protocol.split_seed == $split_seed and
 .split_protocol.selection_scene_count == $sel and
 .split_protocol.confirmation_scene_count == $conf and
 (($split_sha == "" and .split_protocol.scene_partition_rule != "explicit_scene_split_file") or
  ($split_sha != "" and .split_protocol.scene_partition_rule == "explicit_scene_split_file" and
   .split_protocol.scene_split_file_sha256 == $split_sha)) and
 (.selection_scenes | length) == $sel and
 (.confirmation_scenes | length) == $conf and
 .fusion_mode == "objectnav_v182b_source" and
 .reference_frame == "bare_mtu3d" and
 .status == "phase1_ready" and (($need_pos == 0) or (.best_step > 0)) and
 .shared_point_free_task_adapter_used == false and
 .shared_task_adapter_checkpoint_sha256 == null and
 .v182_onpolicy_label_acceptance.passed == true and
 .v182_onpolicy_label_acceptance.rollout_policy == "frozen_mtu3d_baseline" and
 .v182b_cache_provenance_audit.passed == true and
 .v182b_step0_bare_reference_audit.passed == true and
 .v182_dynamic_layer34_source_audit.passed == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
 .frozen_integrity.v182_quality_gate_frozen_unchanged_or_absent == true and
 .frozen_integrity.trainable_bridge_state_changed == true and
 .trainable_report.trainable_parameter_count == 2934144 and
 .nonzero_bridge_gradient_steps > 0
' "$OUTPUT/training_report.json" >/dev/null
printf 'v182b bare phase-A seed %s split_seed %s: COMPLETE (%s)\n' "$SEED" "$SPLIT_SEED" "$OUTPUT"
