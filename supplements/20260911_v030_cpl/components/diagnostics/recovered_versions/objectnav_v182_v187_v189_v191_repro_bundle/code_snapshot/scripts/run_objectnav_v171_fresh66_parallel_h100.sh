#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v154_v142_fresh66_24scene_20260819/selection.json"
controller="$runtime/ptv3/objectnav_v171_early_token_ground_fast_three_seed_controller_20260821"
aggregate="$controller/aggregate.json"
training_prereg="$controller/preregistration.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V171_FRESH66_ROOT:-$runtime/objectnav_hm3d_v2/v171_early_token_ground_fresh66_r1_20260821}"

test ! -e "$out"
for file in "$selection" "$aggregate" "$training_prereg" "$task"; do test -s "$file"; done
jq -e '
  .schema == "nav3r-hm3d-objectnav-selection/v6-heldout-model" and
  .split == "val" and .episode_count == 66 and .unique_scene_count == 24 and
  .development_scene_overlap_count == 0 and
  (.category_counts | to_entries | all(.value == 11)) and
  .selection_sha256 == "0ed142f406ec864d933938da24a35b18ab999e677393545a10251edbe1b2784b"
' "$selection" >/dev/null
jq -e '.schema == "nav3r-objectnav-v171-fast-three-seed-aggregate/v1" and .passed == true' "$aggregate" >/dev/null
seed="$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")"
model="$runtime/ptv3/objectnav_v171_early_token_ground_fast_seed${seed}_20260821"
adapter="$model/best_adapter_v171.pt"
report="$model/training_report.json"
for file in "$adapter" "$report"; do test -s "$file"; done
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$training_prereg" "$stage" "$seed" <<'PY'
import hashlib,json,pathlib,sys
target,selection,aggregate,training_prereg,stage=map(pathlib.Path,sys.argv[1:6]); seed=int(sys.argv[6])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
payload={
 'schema':'nav3r-objectnav-v171-fresh66-preregistration/v1',
 'created_before_navigation_outcomes':True,
 'role':'fresh_66_episode_24_scene_stability_test_disjoint_from_dev12',
 'split':'official HM3D ObjectNav-v2 val','episode_count':66,'scene_count':24,
 'conditions':['baseline','correct'],'selected_seed':seed,
 'seed_selection_rule':'largest official heldout-train online-action gain',
 'selection_internal_sha256':'0ed142f406ec864d933938da24a35b18ab999e677393545a10251edbe1b2784b',
 'selection_file_sha256':sha(selection),'development_scene_overlap_count':0,
 'initial_scan_steps':12,'maximum_episode_steps':500,
 'videos_required':True,'video_count_expected':132,
 'gpu_schedule':'GPU4/5/6/7; one baseline and one correct shard per GPU; frozen protocol',
 'positive_small_gain_gate':'positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG',
 'bootstrap_ci_reported_not_hard_gate':True,
 'training_aggregate_sha256':sha(aggregate),'training_preregistration_sha256':sha(training_prereg),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v171_fresh66.py',
  'scripts/run_objectnav_v171_fresh66_parallel_h100.sh',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py',
  'nav3r/integration/mtu3d_ptv3_early_token_srt_v170.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

run_job() {
  local label="$1" policy="$2" gpu="$3" indices="$4" report_arg="$5" aggregate_arg="$6"
  OBJECTNAV_V26_CODE_ROOT="$stage" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$out/$label/gpu${gpu}" \
  OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" OBJECTNAV_V171_FAST_AGGREGATE_REPORT="$aggregate_arg" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}_gpu${gpu}.log" 2>&1
}

gpus=(4 5 6 7)
ranges=(0-16 17-33 34-49 50-65)
pids=()
for slot in "${!gpus[@]}"; do
  gpu="${gpus[$slot]}"; indices="${ranges[$slot]}"
  run_job baseline mtu3d_baseline "$gpu" "$indices" "" "" & pids+=("$!")
  run_job "seed${seed}_correct" nav3r_zplusm_mtu3d "$gpu" "$indices" "$report" "$aggregate" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition in baseline "seed${seed}_correct"; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 4
  audit_args=(--selection "$selection" --indices 0-65 --expected-control-mode none \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --output "$out/${condition}_chain_audit.json")
  video_args=()
  if [[ "$condition" == baseline ]]; then
    audit_args+=(--expected-policy mtu3d_baseline)
  else
    audit_args+=(--expected-policy nav3r_zplusm_mtu3d --require-zplusm \
      --expected-adapter-kind candidate_local_v171 \
      --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")")
  fi
  for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
  "$python" "$stage/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$stage/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" \
    --output "$out/${condition}_video_audit.json"
done

"$python" "$stage/scripts/analyze_objectnav_v171_fresh66.py" \
  --root "$out" --selection "$selection" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v171 fresh66 baseline/correct parallel panel: COMPLETE\n'
