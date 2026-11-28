#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817"
selection="$panel/selection.json"
partition="$panel/partition_audit.json"
source="$runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
adapter="$source/best_adapter_v172.pt"
report="$source/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
pilot="$runtime/objectnav_hm3d_v2/v175_bounded_source_two_scene_r2_20260821/analysis.json"
out="${OBJECTNAV_V175_DEV12_ROOT:-$runtime/objectnav_hm3d_v2/v175_bounded_source_dev12_r1_20260821}"

test ! -e "$out"
for file in "$selection" "$partition" "$adapter" "$report" "$task" "$pilot"; do test -s "$file"; done
jq -e '.status == "pass" and .development_episode_count == 12 and .development_scene_count == 12' "$partition" >/dev/null
jq -e '.schema == "nav3r-objectnav-v175-two-scene-analysis/v1" and .expand_gate.passed == true' "$pilot" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$partition" "$report" "$adapter" "$task" "$pilot" "$stage" <<'PY'
import hashlib,json,pathlib,sys
target,selection,partition,report,adapter,task,pilot,stage=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
source=json.loads(report.read_text())['v172_always_open_bounded_source_selection']
payload={
 'schema':'nav3r-objectnav-v175-dev12-preregistration/v1',
 'created_before_navigation_outcomes':True,
 'role':'fixed_12_scene_development_direction_test_not_final_hidden_test_claim',
 'split':'official HM3D ObjectNav-v2 val','indices':list(range(12)),
 'conditions':['baseline','correct'],'initial_scan_steps':12,'maximum_episode_steps':500,
 'videos_required':True,'video_count_expected':24,
 'source_definition':'frozen v171 early candidate PTv3 tokens plus fixed margin-bounded raw source delta',
 'learned_trust_parameters_used':False,
 'gate_mode':'raw_always_open_only_when_local_point_evidence_exists',
 'heldout_train_source_panel':{
  'sample_count':source['sample_count'],'scene_count':source['scene_count'],
  'baseline_online_action_accuracy':source['baseline_online_action_accuracy'],
  'correct_online_action_accuracy':source['online_action_accuracy'],
  'online_action_rescue_count':source['online_action_rescue_count'],
  'online_action_harm_count':source['online_action_harm_count']},
 'two_scene_expand_gate_sha256':sha(pilot),
 'controls_deferred_until_positive_correct_cloud_result':True,
 'positive_small_gain_gate':'positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG',
 'bootstrap_ci_reported_not_hard_gate':True,
 'selection_sha256':sha(selection),'partition_sha256':sha(partition),
 'source_report_sha256':sha(report),'source_adapter_sha256':sha(adapter),
 'task_adapter_sha256':sha(task),
 'gpu_schedule':'GPU4/5/6/7; 12 two-episode jobs concurrently, three independent jobs per GPU',
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v175_dev12.py',
  'scripts/run_objectnav_v175_dev12_h100.sh',
  'nav3r/integration/mtu3d_ptv3_onpolicy_trust_v172.py',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py',
  'nav3r/integration/mtu3d_ptv3_early_token_srt_v170.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

run_job() {
  local condition="$1" policy="$2" gpu="$3" indices="$4" pilot_flag="$5" report_arg="$6" shard="$7"
  OBJECTNAV_V26_CODE_ROOT="$stage" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$out/$condition/shard${shard}_gpu${gpu}" \
  OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" OBJECTNAV_V175_BOUNDED_SOURCE_PILOT="$pilot_flag" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${condition}_shard${shard}_gpu${gpu}.log" 2>&1
}

pair_indices=(0,1 2,3 4,5 6,7 8,9 10,11)
baseline_gpus=(4 5 6 7 4 6)
correct_gpus=(5 6 7 4 5 7)
pids=()
for slot in "${!pair_indices[@]}"; do
  indices="${pair_indices[$slot]}"
  run_job baseline mtu3d_baseline "${baseline_gpus[$slot]}" "$indices" 0 "" "$slot" & pids+=("$!")
  run_job correct nav3r_zplusm_mtu3d "${correct_gpus[$slot]}" "$indices" 1 "$report" "$slot" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition in baseline correct; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 6
  audit_args=(--selection "$selection" --indices 0-11 --expected-control-mode none \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --output "$out/${condition}_chain_audit.json")
  video_args=()
  if [[ "$condition" == baseline ]]; then
    audit_args+=(--expected-policy mtu3d_baseline)
  else
    audit_args+=(--expected-policy nav3r_zplusm_mtu3d --require-zplusm \
      --expected-adapter-kind candidate_local_v172 \
      --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")")
  fi
  for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
  "$python" "$stage/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$stage/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" \
    --output "$out/${condition}_video_audit.json"
done

"$python" "$stage/scripts/analyze_objectnav_v175_dev12.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v175 fixed dev12 baseline/correct: COMPLETE\n'
