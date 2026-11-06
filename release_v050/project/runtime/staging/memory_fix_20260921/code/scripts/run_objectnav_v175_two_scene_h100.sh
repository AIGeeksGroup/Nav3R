#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
source="$runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
adapter="$source/best_adapter_v172.pt"
report="$source/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V175_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/v175_bounded_source_two_scene_r1_20260821}"
indices=200,203

test ! -e "$out"
for file in "$selection" "$adapter" "$report" "$task"; do test -s "$file"; done
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
jq -e '
  .schema == "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172" and
  .status == "phase1_ready" and .architecture_smoke_use_final_state == true and
  .optimizer_steps == 2 and .formal_hm3d_validation_touched == false and
  .v172_always_open_bounded_source_selection.sample_count == 602 and
  .v172_always_open_bounded_source_selection.scene_count == 29 and
  (.v172_always_open_bounded_source_selection.online_action_accuracy >
   .v172_always_open_bounded_source_selection.baseline_online_action_accuracy) and
  (.v172_always_open_bounded_source_selection.online_action_rescue_count >
   .v172_always_open_bounded_source_selection.online_action_harm_count) and
  .v172_always_open_bounded_source_selection.decision_logits_exact_baseline_every_record == true
' "$report" >/dev/null
test "$(jq -er '.split' "$selection")" = val
test "$(jq -er '.episodes[200].scene_id' "$selection")" = yr17PDCnDDW
test "$(jq -er '.episodes[203].scene_id' "$selection")" = ziup5kvtCCR
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$report" "$adapter" "$task" "$stage" <<'PY'
import hashlib,json,pathlib,sys
target,selection,report,adapter,task,stage=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
source=json.loads(report.read_text())['v172_always_open_bounded_source_selection']
payload={
 'schema':'nav3r-objectnav-v175-two-scene-preregistration/v1',
 'created_before_objectnav_outcomes':True,
 'role':'bounded_early_source_chain_and_direction_pilot_not_formal_efficacy',
 'split':'official HM3D ObjectNav-v2 val','indices':[200,203],
 'scene_ids':['yr17PDCnDDW','ziup5kvtCCR'],'conditions':['baseline','correct'],
 'initial_scan_steps':12,'maximum_episode_steps':500,'videos_required':True,
 'source_definition':'frozen v171 early candidate PTv3 tokens plus fixed margin-bounded raw source delta',
 'learned_trust_parameters_used':False,
 'gate_mode':'raw_always_open_only_when_local_point_evidence_exists',
 'heldout_train_source_panel':{
  'sample_count':source['sample_count'],'scene_count':source['scene_count'],
  'baseline_online_action_accuracy':source['baseline_online_action_accuracy'],
  'correct_online_action_accuracy':source['online_action_accuracy'],
  'online_action_rescue_count':source['online_action_rescue_count'],
  'online_action_harm_count':source['online_action_harm_count']},
 'controls_deferred_until_positive_correct_cloud_result':True,
 'expand_gate':'positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG',
 'selection_sha256':sha(selection),'source_report_sha256':sha(report),
 'source_adapter_sha256':sha(adapter),'task_adapter_sha256':sha(task),
 'gpu_schedule':{'baseline':4,'correct':5},
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v175_two_scene.py',
  'scripts/run_objectnav_v175_two_scene_h100.sh',
  'nav3r/integration/mtu3d_ptv3_onpolicy_trust_v172.py',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py',
  'nav3r/integration/mtu3d_ptv3_early_token_srt_v170.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

run_job() {
  local label="$1" policy="$2" gpu="$3" pilot="$4" report_arg="$5"
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$out/$label" OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V175_BOUNDED_SOURCE_PILOT="$pilot" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_job baseline mtu3d_baseline 4 0 "" & p0=$!
run_job correct nav3r_zplusm_mtu3d 5 1 "$report" & p1=$!
failed=0
for pid in "$p0" "$p1"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v175_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v175 bounded-source two-scene pilot: COMPLETE\n'
