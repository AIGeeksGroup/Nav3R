#!/usr/bin/env bash
# Bare-frame phase B: freeze the bare phase-A source and train only the
# zero-initialized 28,321-parameter candidate quality gate against the RAW
# frozen MTU3D baseline (no v132 / no point-free task adapter anywhere).
# Modeled on launch_objectnav_v182_layer34_gate_formal_h100.sh.
#
# Required env:  OBJECTNAV_V182B_CAPTURE_ROOT  OBJECTNAV_V182B_SEED
#                OBJECTNAV_V182B_GPU           OBJECTNAV_V182B_OUT (must not exist)
#                OBJECTNAV_V182B_SOURCE_DIR    (phase-A output dir)
# Optional env:  OBJECTNAV_V182B_LABEL (default $CAPTURE_ROOT/teacher_labels_complete600.jsonl)
#                OBJECTNAV_V182B_GATE_STEPS (1500)
# Required env:  OBJECTNAV_V182B_SPLIT_SEED  -- must equal the phase-A value (one
#                  shared value across the formal seeds, e.g. 20260918)
#                OBJECTNAV_V182B_SELECTION_SCENES (29) OBJECTNAV_V182B_CONFIRMATION_SCENES (0)
#                OBJECTNAV_V182B_MAX_DECISIONS_PER_SCENE (96) OBJECTNAV_V182B_SELECTION_INTERVAL (250)
#                OBJECTNAV_V182B_SCENE_SPLIT_FILE (optional): explicit 3-way scene split JSON
#                  {schema, split_seed_note, training_scenes, selection_scenes, confirmation_scenes}
#                  passed as the launcher-owned --scene-split-file; it REPLACES the seeded
#                  shuffle (SPLIT_SEED stays required but is informational only), its SHA256
#                  and the three scene counts are written to preregistration.json and the
#                  post-gate checks split_protocol.scene_split_file_sha256.
#                OBJECTNAV_V182B_EXTRA_ARGS (recipe flags appended verbatim, word-split)
#                OBJECTNAV_V182B_CODE (default bare_frame_20260918 staging code)
#                OBJECTNAV_V182B_REQUIRE_BEST_STEP_POSITIVE (default 0)
#                  Preregistered null outcome: step 0 (zero gate == bare baseline)
#                  is an eligible checkpoint; when the selection rule picks it the
#                  trainer reports status phase1_ready with
#                  v182b_null_result.zero_gate_selected == true and this launcher
#                  completes with an explicit "NULL RESULT" line (the adapter equals
#                  the bare baseline and is not deployable as an intervention).
#                  Set 1 to turn a null result into a launcher failure (smokes only;
#                  never for a formal seed).
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="${OBJECTNAV_V182B_CODE:-$ROOT/runtime/staging/bare_frame_20260918/code}"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
CAPTURE="${OBJECTNAV_V182B_CAPTURE_ROOT:?set OBJECTNAV_V182B_CAPTURE_ROOT}"
LABEL="${OBJECTNAV_V182B_LABEL:-$CAPTURE/teacher_labels_complete600.jsonl}"
SEED="${OBJECTNAV_V182B_SEED:?set OBJECTNAV_V182B_SEED}"
GPU="${OBJECTNAV_V182B_GPU:?set OBJECTNAV_V182B_GPU}"
OUTPUT="${OBJECTNAV_V182B_OUT:?set OBJECTNAV_V182B_OUT}"
SOURCE="${OBJECTNAV_V182B_SOURCE_DIR:?set OBJECTNAV_V182B_SOURCE_DIR}"
STEPS="${OBJECTNAV_V182B_GATE_STEPS:-1500}"
SPLIT_SEED="${OBJECTNAV_V182B_SPLIT_SEED:?set OBJECTNAV_V182B_SPLIT_SEED (must equal the phase-A value)}"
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
REQUIRE_BEST_STEP_POSITIVE="${OBJECTNAV_V182B_REQUIRE_BEST_STEP_POSITIVE:-0}"

test ! -e "$OUTPUT"
test -s "$LABEL"
test -s "$SOURCE/best_source_v182b.pt"
test -s "$SOURCE/training_report.json"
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
  --fusion-mode objectnav_v182b_gate
  --initial-point-memory-adapter "$SOURCE/best_source_v182b.pt"
  --initial-point-memory-report "$SOURCE/training_report.json"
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
  --harmful-override-weight 1 --rescue-weight 1 --gate-sparsity-weight 0.01
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise
  --raw-gate-warmup-steps 0 --defer-external-causal-evaluation
  --device cuda:0
  "${EXTRA[@]}"
)

printf '%s\n' "${ARGS[@]}" > "$OUTPUT/trainer_args.txt"
"$PYTHON" - "$OUTPUT/preregistration.json" "$CODE" "$LABEL" "$CAPTURE" \
  "$SOURCE/best_source_v182b.pt" "$SOURCE/training_report.json" "$SEED" "$STEPS" \
  "$SPLIT_SEED" "$SELECTION_SCENES" "$CONFIRMATION_SCENES" "$MAX_DECISIONS" \
  "$OUTPUT/trainer_args.txt" "$EXTRA_ARGS" "$REQUIRE_BEST_STEP_POSITIVE" "$SPLIT_FILE" <<'PY'
import hashlib,json,pathlib,sys
(target,code,label,capture,source,source_report)=map(pathlib.Path,sys.argv[1:7])
seed,steps,split_seed,sel,conf,maxdec=map(int,sys.argv[7:13])
args=pathlib.Path(sys.argv[13]).read_text().splitlines(); extra=sys.argv[14]
split_file=sys.argv[16]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
report=json.loads(source_report.read_text())
if report.get('reference_frame')!='bare_mtu3d' or report.get('fusion_mode')!='objectnav_v182b_source':
 raise SystemExit('phase-A source report is not a bare v182b source')
split_file_info=None
declared_rule=(report.get('split_protocol') or {}).get('scene_partition_rule')
if split_file:
 sp=pathlib.Path(split_file); doc=json.loads(sp.read_text())
 split_file_info={'path':str(sp),'sha256':sha(sp),'schema':doc.get('schema'),
  'split_seed_note':doc.get('split_seed_note'),
  'training_scene_count':len(doc['training_scenes']),
  'selection_scene_count':len(doc['selection_scenes']),
  'confirmation_scene_count':len(doc['confirmation_scenes'])}
 if split_file_info['selection_scene_count']!=sel or split_file_info['confirmation_scene_count']!=conf:
  raise SystemExit('OBJECTNAV_V182B_SCENE_SPLIT_FILE counts differ from OBJECTNAV_V182B_SELECTION_SCENES/CONFIRMATION_SCENES')
 if declared_rule!='explicit_scene_split_file' or (report.get('split_protocol') or {}).get('scene_split_file_sha256')!=split_file_info['sha256']:
  raise SystemExit('phase-A source report does not declare this scene split file (rule/SHA256)')
elif declared_rule=='explicit_scene_split_file':
 raise SystemExit('phase A used an explicit scene split file; set OBJECTNAV_V182B_SCENE_SPLIT_FILE to the same file')
files=['scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
       'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
       'scripts/train_ptv3_candidate_token_ranker_v43.py',
       'scripts/launch_objectnav_v182b_gate_h100.sh',
       'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
       'nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py',
       'nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py',
       'nav3r/integration/mtu3d_ptv3_candidate_memory_v77.py',
       'nav3r/integration/mtu3d_ptv3_candidate_memory_v76.py',
       'scripts/launch_objectnav_v182b_source_h100.sh']
payload={
 'schema':'nav3r-objectnav-v182b-bare-gate-preregistration/v1',
 'created_before_training_results':True,
 'reference_frame':'bare_mtu3d',
 'baseline_definition':'raw_frozen_mtu3d_logits_from_bare_onpolicy_capture',
 'shared_point_free_task_adapter_v132':'forbidden_everywhere',
 'data':{'split':'official_hm3d_train_only','rollout_policy':'frozen_mtu3d_baseline',
         'capture_root':str(capture),'label_path':str(label),'label_sha256':sha(label),
         'scene_partition':{'rule':'reuse_phase_A_declared_partition_exactly',
                            'phase_a_scene_partition_rule':declared_rule,
                            'scene_split_file':split_file_info,
                            'split_seed_informational_only':bool(split_file),
                            'split_seed':split_seed,'selection_scene_count':sel,
                            'confirmation_scene_count':conf,
                            'declared_training_scene_count':len(report.get('training_scenes') or []),
                            'declared_selection_scene_count':len(report.get('selection_scenes') or []),
                            'declared_confirmation_scenes':report.get('confirmation_scenes'),
                            'split_seed_shared_across_formal_seeds':True,
                            'confirmation_rows_used_for_training_or_selection':False,
                            'confirmation_decision_caches_opened_by_trainer':False},
         'maximum_decisions_per_scene':maxdec,'formal_validation_touched':False},
 'frozen_source':{'dir':str(source.parent),'adapter_sha256':sha(source),'report_sha256':sha(source_report),
                  'source_best_step':report.get('best_step')},
 'architecture':{'phase':'B_candidate_quality_gate','source_frozen':True,
   'trainable':['query_projection','source_delta_projection','reconstruction_quality_projection','zero_initialized_score_head'],
   'expected_trainable_parameter_count':28321,
   'formula':'tanh(candidate_score)*Q_recon*has_local_ptv3',
   'insertion':'once_after_mtu3d_layer3_before_layer4','post_logit_residual':False,
   'task_residual_added':False,
   'deployment_payload_schema':'nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182',
   'deployment_payload_reference_frame':'bare_mtu3d'},
 'optimization':{'seed':seed,'steps':steps,
   'recipe_R0_defaults':{'ground_weight':1.0,'decision_weight':1.0,'ranking_weight':.5,
     'baseline_preservation_weight':1.0,'source_rescue_weight':1.0,'gate_sparsity_weight':.01,
     'gate_learning_rate':5e-4,'controls_used':False,
     'selection':'ground_preservation (online_action_rescue_minus_harm_then_accuracy)',
     'step0_eligible_for_selection':True},
   'null_outcome_rule':{
     'declared':True,
     'rule':'step 0 (zero-initialized quality gate == bare frozen MTU3D baseline, bitwise) is an eligible checkpoint under the preregistered selection; if it is selected, no evaluated trained gate beat the bare baseline on the selection scenes',
     'reported_as':'training_report.status == phase1_ready with v182b_null_result.zero_gate_selected == true (waived post-restore checks: trained_public_gate_nonzero, trainable_bridge_state_changed; every bare-frame gate kept)',
     'consequence':'the adapter equals the bare baseline and is NOT deployable as an intervention; the seed counts as a preregistered null result, not as a failed run, and is not re-run',
     'launcher_fails_on_null_result':bool(int(sys.argv[15]))},
   'extra_recipe_args':extra,
   'effective_trainer_argv':args},
 'predeclared_evaluation':{
   'confirmation_scenes_reserved_for_one_external_evaluation':True,
   'deployment_rule':'v183_active_class_safe_arbitration_over_bare_mtu3d_baseline',
   'formal_hm3d_validation_used_for_any_selection':False},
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
 .schema == "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182b" and
 .fusion_mode == "objectnav_v182b_gate" and
 .reference_frame == "bare_mtu3d" and
 .status == "phase1_ready" and
 (
   (.best_step > 0 and .v182b_null_result.zero_gate_selected == false and
    .frozen_integrity.trainable_bridge_state_changed == true and
    .v182_dynamic_layer34_source_audit.trained_public_gate_nonzero == true)
   or
   ($need_pos == 0 and .best_step == 0 and .v182b_null_result.zero_gate_selected == true and
    .v182b_null_result.deployable_as_intervention == false and
    .frozen_integrity.trainable_bridge_state_changed == false)
 ) and
 .split_protocol.split_seed == $split_seed and
 .split_protocol.selection_scene_count == $sel and
 .split_protocol.confirmation_scene_count == $conf and
 (($split_sha == "" and .split_protocol.scene_partition_rule != "explicit_scene_split_file") or
  ($split_sha != "" and .split_protocol.scene_partition_rule == "explicit_scene_split_file" and
   .split_protocol.scene_split_file_sha256 == $split_sha)) and
 (.selection_scenes | length) == $sel and
 (.confirmation_scenes | length) == $conf and
 .shared_point_free_task_adapter_used == false and
 .shared_task_adapter_checkpoint_sha256 == null and
 .v182_onpolicy_label_acceptance.passed == true and
 .v182_onpolicy_label_acceptance.rollout_policy == "frozen_mtu3d_baseline" and
 .v182b_cache_provenance_audit.passed == true and
 .v182b_step0_bare_reference_audit.passed == true and
 .v182_frozen_source_load.complete == true and
 .v182_dynamic_layer34_source_audit.passed == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
 .frozen_integrity.v182_phase_a_source_frozen_unchanged_or_absent == true and
 .frozen_integrity.optimizer_steps_positive == true and
 .trainable_report.trainable_parameter_count == 28321 and
 .nonzero_bridge_gradient_steps > 0
' "$OUTPUT/training_report.json" >/dev/null
if [[ "$(jq -r '.v182b_null_result.zero_gate_selected' "$OUTPUT/training_report.json")" == "true" ]]; then
  printf 'v182b bare phase-B seed %s split_seed %s: NULL RESULT (preregistered: step 0 zero gate == bare baseline selected; adapter not deployable as an intervention) (%s)\n' "$SEED" "$SPLIT_SEED" "$OUTPUT"
else
  printf 'v182b bare phase-B seed %s split_seed %s: COMPLETE (%s)\n' "$SEED" "$SPLIT_SEED" "$OUTPUT"
fi
