#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V166_CODE_ROOT:-$root/runtime/staging/v166_joint_action_fusion_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
aggregate="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819/aggregate_r2_20260820/v166_e2e_oof_aggregate.json"
seed=777
fold=0
indices=1
model="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819"
adapter="$model/best_adapter_v166.pt"
report="$model/training_report.json"
task_adapter="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V166_SMOKE_ROOT:-$runtime/objectnav_hm3d_v2/v166_external_fold0_chain_smoke_r1_20260820}"

for file in "$selection" "$aggregate" "$adapter" "$report" "$task_adapter"; do
  test -s "$file"
done
test "$(jq -er '.split' "$selection")" = train
test "$(jq -er '.episodes[1].scene_id' "$selection")" = fRZhp6vWGw7
jq -e '.external_scenes | index("fRZhp6vWGw7") != null' "$report" >/dev/null
jq -e '
  .schema == "nav3r-objectnav-v166-e2e-oof-aggregate/v1"
  and .gates.complete_15_of_15 == true
  and .gates.each_seed_correct_minus_baseline_gain_positive == true
  and .gates.correct_minus_baseline_scene_ci_low_positive == true
  and .gates.correct_minus_coordinate_scene_ci_low_positive == true
  and .formal_hm3d_dev_or_validation_touched == false
' "$aggregate" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task_adapter" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"

mkdir -p "$out/logs"
"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$adapter" "$report" "$task_adapter" "$code" <<'PY'
import hashlib, json, pathlib, sys

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

target, selection, aggregate, adapter, report, task, code = map(pathlib.Path, sys.argv[1:])
payload={
  "schema":"nav3r-objectnav-v166-external-fold-chain-smoke-preregistration/v1",
  "role":"implementation_and_chain_smoke_not_efficacy_estimate",
  "split":"official_hm3d_train",
  "external_fold":0,
  "indices":[1],
  "scene_ids":["fRZhp6vWGw7"],
  "seed":777,
  "conditions":["baseline","correct","pre_ptv3_axis_scramble","ptv3_backbone_zero"],
  "maximum_episode_steps":20,
  "formal_hm3d_dev_or_validation_touched":False,
  "videos_required":True,
  "selection":{"path":str(selection),"sha256":sha(selection)},
  "aggregate":{"path":str(aggregate),"sha256":sha(aggregate),"passed":False},
  "adapter":{"path":str(adapter),"sha256":sha(adapter)},
  "training_report":{"path":str(report),"sha256":sha(report)},
  "task_adapter":{"path":str(task),"sha256":sha(task)},
  "code_sha256":{
    name:sha(code/name) for name in [
      "scripts/mtu3d_objectnav_worker.py",
      "scripts/run_mtu3d_objectnav_ab.py",
      "scripts/run_objectnav_v26_eval_h100.sh",
      "nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py",
    ]
  },
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
PY

run_eval() {
  local policy="$1" control="$2" gpu="$3" name="$4"
  local exploratory=0 adapter_report=""
  if [[ "$policy" == nav3r_zplusm_mtu3d ]]; then
    exploratory=1
    adapter_report="$report"
  fi
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=train \
  OBJECTNAV_V26_EVAL_ROOT="$out/$name" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
  OBJECTNAV_V26_ADAPTER_REPORT="$adapter_report" \
  OBJECTNAV_V166_EXPLORATORY_OOF="$exploratory" \
  OBJECTNAV_V26_MAX_STEPS=20 \
  OBJECTNAV_V26_CHAIN_SMOKE=1 \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/$name.log" 2>&1
}

pids=()
names=(baseline correct coordinate ptv3_zero)
run_eval mtu3d_baseline none 4 baseline & pids+=("$!")
run_eval nav3r_zplusm_mtu3d none 5 correct & pids+=("$!")
run_eval nav3r_zplusm_mtu3d pre_ptv3_axis_scramble 6 coordinate & pids+=("$!")
run_eval nav3r_zplusm_mtu3d ptv3_backbone_zero 7 ptv3_zero & pids+=("$!")
failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    printf 'v166 chain smoke failed: %s\n' "${names[$index]}" >&2
    failed=1
  fi
done
test "$failed" -eq 0

"$python" - "$out" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])

def one(name):
    files=list((root/name).rglob('records_*.jsonl'))
    assert len(files)==1,(name,files)
    rows=[json.loads(line) for line in files[0].read_text(encoding='utf-8').splitlines() if line]
    assert len(rows)==1,(name,len(rows))
    row=rows[0]
    assert row['status']=='complete',(name,row.get('status'))
    assert pathlib.Path(row['video']).stat().st_size>1000,(name,'video')
    return row

rows={name:one(name) for name in ('baseline','correct','coordinate','ptv3_zero')}
for name in ('correct','coordinate','ptv3_zero'):
    row=rows[name]
    assert row['point_adapter_kind']=='candidate_local_v166',(name,row.get('point_adapter_kind'))
    acc=row.get('v166_runtime_acceptance') or {}
    assert acc.get('heldout_fold_checks_passed') is True,(name,acc)
    assert acc.get('formal_efficacy_claim_eligible') is False,(name,acc)
    audits=[(d.get('details') or {}).get('v166_joint_action_audit') or {} for d in row.get('decision_trace',[])]
    assert audits and all(a.get('gate_mode')=='public' for a in audits),(name,audits[:1])
coord=rows['coordinate']
controls=[(d.get('details') or {}).get('pre_ptv3_coordinate_control') for d in coord.get('decision_trace',[])]
controls=[c for c in controls if c]
assert controls,("coordinate","missing pre-PTv3 audit")
assert all(c.get('mode')=='pre_ptv3_axis_scramble' for c in controls)
assert all(c.get('input_feature_tensor_exact') is True for c in controls)
assert min(float(c.get('coordinate_changed_fraction',0.0)) for c in controls)>0.99
baseline=rows['baseline']; zero=rows['ptv3_zero']
assert baseline['identity_sha256']==zero['identity_sha256']
assert [step['action'] for step in baseline['action_trace']] == [
    step['action'] for step in zero['action_trace']
], 'PTv3-zero primitive-action sequence did not return to shared baseline'
for key in ('final_dtg_m','path_length_m','collisions','forward_actions','soft_spl'):
    assert baseline[key] == zero[key], ('PTv3-zero trajectory metric drift', key)
baseline_decisions=baseline.get('decision_trace',[])
zero_decisions=zero.get('decision_trace',[])
assert len(baseline_decisions)==len(zero_decisions)>0
for base_decision,zero_decision in zip(baseline_decisions,zero_decisions):
    for key in ('target_world','is_object_target','raw_model_target_world','raw_model_is_object_target'):
        assert base_decision.get(key)==zero_decision.get(key), ('PTv3-zero decision drift',key)
    base_details=base_decision.get('details') or {}
    zero_details=zero_decision.get('details') or {}
    for key in ('is_object_decision','selected_object_index','selected_frontier_index'):
        assert base_details.get(key)==zero_details.get(key), ('PTv3-zero selection drift',key)
    audit=zero_details.get('v166_joint_action_audit') or {}
    assert audit.get('ground_delta_max_abs')==0.0,audit
    assert audit.get('decision_delta_max_abs')==0.0,audit
    assert audit.get('decision_logits_exact_baseline') is True,audit
correct_details=(rows['correct']['decision_trace'][0].get('details') or {})
coordinate_details=(rows['coordinate']['decision_trace'][0].get('details') or {})
correct_logits=[float(value) for value in correct_details.get('ground_logits') or []]
coordinate_logits=[float(value) for value in coordinate_details.get('ground_logits') or []]
assert len(correct_logits)==len(coordinate_logits)>0
correct_coordinate_ground_max_abs=max(
    abs(a-b) for a,b in zip(correct_logits,coordinate_logits)
)
assert correct_coordinate_ground_max_abs>0.0
summary={
  'schema':'nav3r-objectnav-v166-external-fold-chain-smoke-audit/v1',
  'status':'passed',
  'episode_identity':baseline['identity_sha256'],
  'conditions':{name:{
    'steps':row['steps'],'success_010m':row['success_010m'],
    'success_025m':row['success_025m'],'final_dtg_m':row['final_dtg_m'],
    'video':row['video']} for name,row in rows.items()},
  'ptv3_zero_primitive_action_sequence_exact_baseline':True,
  'ptv3_zero_selected_waypoint_exact_baseline':True,
  'ptv3_zero_trajectory_metrics_exact_baseline':True,
  'ptv3_zero_point_residual_exact_zero':True,
  'pre_ptv3_axis_scramble_coordinate_changed_fraction_min':min(float(c['coordinate_changed_fraction']) for c in controls),
  'pre_ptv3_axis_scramble_feature_tensor_exact':True,
  'correct_coordinate_ground_logits_max_abs':correct_coordinate_ground_max_abs,
  'formal_efficacy_claim_eligible':False,
}
(root/'chain_smoke_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY

printf 'ObjectNav v166 external-fold chain smoke: PASS\n'
