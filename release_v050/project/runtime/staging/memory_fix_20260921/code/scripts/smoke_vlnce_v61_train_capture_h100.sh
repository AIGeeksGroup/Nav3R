#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
main_exp="$runtime/vlnce/nav3r_v61_instruction_fusion_20260817"
exp="$main_exp/train_capture_smoke2"
capture="$exp/capture"
full_selection="$main_exp/train_selection180.json"
selection="$exp/train_selection2.json"
mkdir -p "$exp" "$capture"

"$python" "$code/scripts/truncate_vlnce_selection_v31.py" \
  --input "$full_selection" --count 2 --output "$selection"
VLNCE_EXP_ROOT="$exp" VLNCE_TRAIN_SELECTION="$selection" \
VLNCE_SPLIT=train VLNCE_CAPTURE_TRAINING_ROOT="$capture" \
VLNCE_DISABLE_TASK_ADAPTER=1 VLNCE_TRAIN_MAX_SHARD=0 \
  bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
    run mtu3d_baseline 3 0,1 0 >"$exp/collector.log" 2>&1

record=("$exp/train_mtu3d_baseline_shard0"/records_*.jsonl)
label="$exp/train_mtu3d_baseline_shard0/teacher_labels.jsonl"
test "${#record[@]}" -eq 1
test -s "${record[0]}"
test -s "$label"
"$python" "$code/scripts/merge_online_teacher_labels_v30.py" \
  --selection "$selection" --record "${record[0]}" --label "$label" \
  --expected-episode-count 2 \
  --expected-teacher-schema nav3r-vlnce-training-teacher/v30 \
  --expected-task vlnce --output "$capture/teacher_labels_complete2.jsonl" \
  --report "$capture/teacher_merge_report.json"
"$python" "$code/scripts/audit_online_candidate_cache_v26.py" \
  --label "$capture/teacher_labels_complete2.jsonl" --record "${record[0]}" \
  --cache-root "$capture/decision_caches" --require-semantic-dim 768 \
  --require-frozen-mtu3d-goal-dim 768 --output "$capture/cache_audit.json"
"$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
  --selection "$selection" --record "${record[0]}" \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy \
    reset_before_rotation_after_rejection \
  --output "$capture/training_chain_audit.json"
"$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
  --record "${record[0]}" --policy mtu3d_baseline \
  --output "$capture/zplusm_quality_complete2.json"
touch "$exp/smoke.pass"
