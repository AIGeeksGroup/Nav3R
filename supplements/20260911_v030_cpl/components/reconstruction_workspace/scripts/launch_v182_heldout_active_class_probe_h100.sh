#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
WRAPPER="$ROOT/runtime/staging/v183_active_class_safe_20260823/scripts/probe_v182_active_class_risk.py"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
OUT="$ROOT/runtime/ptv3/v182_heldout_active_class_probe_seed123_20260823"
TASK="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
CAPTURE="$ROOT/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822"
SOURCE="$ROOT/runtime/ptv3/objectnav_v182_layer34_source_formal_r2_seed123_20260823"
GATE="$ROOT/runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"

test -s "$OUT/preregistration.json"
test ! -e "$OUT/training_report.json"
test -s "$GATE/best_adapter_v182.pt"
test -s "$SOURCE/best_source_v182.pt"
test -s "$CAPTURE/teacher_labels_complete600.jsonl"

export PYTHONPATH="$CODE:$CODE/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8

set +e
"$PYTHON" "$WRAPPER" \
  --gate-checkpoint "$GATE/best_adapter_v182.pt" \
  --trainer "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" -- \
  --project-root "$CODE" --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth" \
  --fusion-mode objectnav_v182_gate \
  --shared-task-adapter "$TASK/best_objectnav_task_adapter.pt" \
  --shared-task-report "$TASK/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --initial-point-memory-adapter "$SOURCE/best_source_v182.pt" \
  --initial-point-memory-report "$SOURCE/training_report.json" \
  --label "$CAPTURE/teacher_labels_complete600.jsonl" --output-dir "$OUT" \
  --seed 123 --steps 1 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 1e-30 --gate-learning-rate 1e-30 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --harmful-override-weight 1 --rescue-weight 1 --gate-sparsity-weight 0.01 \
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 --v170-fast-baseline-correct-zero-only \
  --device cuda:0 >"$OUT/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then
  exit "$rc"
fi

test -s "$OUT/final_causal_records.jsonl"
test -s "$OUT/training_report.json"
"$PYTHON" - "$GATE/best_adapter_v182.pt" "$OUT/best_adapter_v182.pt" "$OUT/training_report.json" <<'PY'
import json,pathlib,sys,torch
source,target,report=map(pathlib.Path,sys.argv[1:])
a=torch.load(source,map_location='cpu',weights_only=False)
b=torch.load(target,map_location='cpu',weights_only=False)
assert a['schema']==b['schema']=='nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182'
assert set(a['state_dict'])==set(b['state_dict'])
assert all(torch.equal(a['state_dict'][k],b['state_dict'][k]) for k in a['state_dict'])
r=json.loads(report.read_text())
assert r['final_causal_evaluation']['conditions_evaluated']==[
    'baseline','correct','ptv3_backbone_zero']
assert r['final_causal_evaluation']['strict_bridge_gate'][
    'ptv3_zero_exact_cached_baseline_every_record'] is True
pathlib.Path(report.parent/'frozen_probe_complete.json').write_text(json.dumps({
    'schema':'nav3r-v182-heldout-active-class-risk-probe-completion/v1',
    'selected_gate_state_exact':True,
    'ptv3_zero_exact_baseline':True,
    'record_count':r['final_causal_evaluation']['record_count'],
    'report_status_expected_non_efficacy':r['status'],
},indent=2)+'\n')
PY

printf 'v182 heldout active-class probe: COMPLETE\n'
