#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
python="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
task_dir="$root/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
source_dir="$root/runtime/ptv3/objectnav_v171_early_token_ground_fast_seed42_20260821"
capture="$root/runtime/objectnav_hm3d_v2/v172_v171_onpolicy_capture_train240_r1_20260821"
label="$capture/teacher_labels_complete240.jsonl"
output="${OBJECTNAV_V176_PROBE_ROOT:-$root/runtime/ptv3/objectnav_v176_advantage_probe_r1_20260821}"
gpu="${OBJECTNAV_V176_PROBE_GPU:-6}"

test ! -e "$output"
for file in "$label" "$capture/collection_report.json" \
  "$source_dir/best_adapter_v171.pt" "$source_dir/training_report.json" \
  "$task_dir/best_objectnav_task_adapter.pt" "$task_dir/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$code/scripts/analyze_objectnav_v176_advantage_probe.py" \
  "$code/nav3r/integration/mtu3d_ptv3_onpolicy_trust_v172.py"; do test -s "$file"; done
mkdir -p "$output"

"$python" - "$output/preregistration.json" "$code" "$label" "$source_dir/best_adapter_v171.pt" <<'PY'
import hashlib,json,pathlib,sys
target,code,label,source=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
payload={
 'schema':'nav3r-objectnav-v176-advantage-probe-preregistration/v1',
 'created_before_probe_results':True,
 'role':'train_only_deployment_feature_rescue_harm_separability_probe',
 'candidate_models':['confidence_linear','quality_linear','full_linear','full_mlp16'],
 'ensemble_seeds':[42,123,777],
 'train_scene_oof_folds':5,
 'threshold_rule':'maximize rescue-minus-harm, then rescue, fewer harm/neutral; train-scene OOF only',
 'heldout_train_used_once_after_candidate_and_threshold_selection':True,
 'formal_hm3d_validation_touched':False,
 'label_sha256':sha(label),'frozen_v171_source_sha256':sha(source),
 'code_sha256':{name:sha(code/name) for name in [
  'scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
  'scripts/analyze_objectnav_v176_advantage_probe.py',
  'scripts/run_objectnav_v176_advantage_probe_h100.sh',
  'nav3r/integration/mtu3d_ptv3_onpolicy_trust_v172.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

export PYTHONPATH="$code:$code/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8

set +e
"$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$root/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$root/runtime/ptv3/checkpoints/sonata.pth" \
  --fusion-mode objectnav_v172 \
  --shared-task-adapter "$task_dir/best_objectnav_task_adapter.pt" \
  --shared-task-report "$task_dir/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --initial-point-memory-adapter "$source_dir/best_adapter_v171.pt" \
  --initial-point-memory-report "$source_dir/training_report.json" \
  --label "$label" --output-dir "$output" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0005 --gate-learning-rate 0.001 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --harmful-override-weight 2 --rescue-weight 1 \
  --gate-sparsity-weight 0.05 --advantage-gate-weight 1 \
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation --v171-fast-baseline-correct-zero-only \
  --v172-export-advantage-probe --device cuda:0 >"$output/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi

jq -e '
 .schema == "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172" and
 .formal_hm3d_validation_touched == false and .optimizer_steps == 2 and
 (.v172_always_open_bounded_source_training_probe.v172_advantage_probe_records | length) > 0 and
 (.v172_always_open_bounded_source_selection.v172_advantage_probe_records | length) == 602 and
 .v172_dynamic_onpolicy_trust_audit.passed == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.v172_frozen_v171_early_token_source_unchanged_or_absent == true
' "$output/training_report.json" >/dev/null

"$python" "$code/scripts/analyze_objectnav_v176_advantage_probe.py" \
  --report "$output/training_report.json" \
  --preregistration "$output/preregistration.json" \
  --output "$output/analysis.json" >"$output/analysis.stdout.json"
printf 'ObjectNav v176 deployment-feature advantage probe: COMPLETE\n'
