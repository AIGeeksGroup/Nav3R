#!/usr/bin/env bash
set -euo pipefail

version="${1:?usage: $0 v187|v189|v191}"
root="${NAV3R_OBJECTNAV_ROOT:-/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814}"
runtime="${NAV3R_OBJECTNAV_RUNTIME:-$root/runtime}"
recovery="${NAV3R_OBJECTNAV_RECOVERY:-$runtime/publication/recovery_v182_v191_20260831}"
code="${OBJECTNAV_RECOVERY_CODE_ROOT:-$recovery/code/v187_formal/code}"
evidence="$runtime/staging/v183_active_class_safe_20260823/evidence"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
wrong_bank="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/wrong_scene_bank_safe.jsonl"
summary="$recovery/smoke_reproduction/scripts/summarize_small_reproduction.py"

case "$version" in
  v187)
    selection="$evidence/v187_identity_fresh66_selection.json"
    indices="${OBJECTNAV_RECOVERY_INDICES:-0,1}"
    out="${OBJECTNAV_RECOVERY_ROOT:-$recovery/smoke_reproduction/v187_fresh2_r2_20260831}"
    conditions=(baseline correct)
    modes=(none none)
    policies=(mtu3d_baseline nav3r_zplusm_mtu3d)
    actives=(0 1)
    counterfactuals=(0 1)
    gpus=(4 4)
    maximum_parallel_jobs=2
    ;;
  v189)
    selection="$recovery/code/v189/v187_identity_fresh66_selection.json"
    indices="${OBJECTNAV_RECOVERY_INDICES:-34,35}"
    out="${OBJECTNAV_RECOVERY_ROOT:-$recovery/smoke_reproduction/v189_core_controls_fresh2_r2_20260831}"
    # Re-run the inherited reference arms plus the three most diagnostic V189
    # controls.  The seven-arm full sample remains the formal V189 evidence.
    conditions=(baseline correct coordinate ptv3_zero wrong_scene_1)
    modes=(none none pre_ptv3_axis_scramble ptv3_backbone_zero wrong_scene_1)
    policies=(mtu3d_baseline nav3r_zplusm_mtu3d nav3r_zplusm_mtu3d nav3r_zplusm_mtu3d nav3r_zplusm_mtu3d)
    actives=(0 1 1 1 1)
    counterfactuals=(0 1 0 0 0)
    gpus=(6 6 6 6 6)
    maximum_parallel_jobs=4
    ;;
  v191)
    selection="$recovery/code/v191/v191_fresh320_selection.json"
    indices="${OBJECTNAV_RECOVERY_INDICES:-60,61}"
    out="${OBJECTNAV_RECOVERY_ROOT:-$recovery/smoke_reproduction/v191_fresh320_subset2_r2_20260831}"
    conditions=(baseline correct raw_rgbd)
    modes=(none none raw_rgbd_ptv3)
    policies=(mtu3d_baseline nav3r_zplusm_mtu3d nav3r_zplusm_mtu3d)
    actives=(0 1 1)
    counterfactuals=(0 1 0)
    gpus=(7 7 7)
    maximum_parallel_jobs=1
    ;;
  *) printf 'unsupported version: %s\n' "$version" >&2; exit 2 ;;
esac

if [[ -n "${OBJECTNAV_RECOVERY_ONLY_CONDITION:-}" ]]; then
  requested_condition="$OBJECTNAV_RECOVERY_ONLY_CONDITION"
  found=0
  filtered_conditions=(); filtered_modes=(); filtered_policies=()
  filtered_actives=(); filtered_counterfactuals=(); filtered_gpus=()
  for slot in "${!conditions[@]}"; do
    if [[ "${conditions[$slot]}" == "$requested_condition" ]]; then
      filtered_conditions+=("${conditions[$slot]}")
      filtered_modes+=("${modes[$slot]}")
      filtered_policies+=("${policies[$slot]}")
      filtered_actives+=("${actives[$slot]}")
      filtered_counterfactuals+=("${counterfactuals[$slot]}")
      filtered_gpus+=("${gpus[$slot]}")
      found=1
    fi
  done
  [[ "$found" == 1 ]] || {
    printf 'unknown condition for %s: %s\n' "$version" "$requested_condition" >&2
    exit 2
  }
  conditions=("${filtered_conditions[@]}")
  modes=("${filtered_modes[@]}")
  policies=("${filtered_policies[@]}")
  actives=("${filtered_actives[@]}")
  counterfactuals=("${filtered_counterfactuals[@]}")
  gpus=("${filtered_gpus[@]}")
fi
if [[ -n "${OBJECTNAV_RECOVERY_GPU:-}" ]]; then
  for slot in "${!gpus[@]}"; do gpus[$slot]="$OBJECTNAV_RECOVERY_GPU"; done
fi
maximum_parallel_jobs="${OBJECTNAV_RECOVERY_MAX_PARALLEL_JOBS:-$maximum_parallel_jobs}"
if (( maximum_parallel_jobs < 1 )); then
  printf 'OBJECTNAV_RECOVERY_MAX_PARALLEL_JOBS must be positive\n' >&2
  exit 2
fi
expected_episodes="$(awk -F, '{print NF}' <<<"$indices")"

test ! -e "$out"
for file in "$selection" "$mechanism" "$aggregate" "$task" "$adapter" "$report" \
  "$summary" "$code/scripts/run_objectnav_v26_eval_h100.sh" \
  "$code/scripts/run_mtu3d_objectnav_ab.py"; do test -s "$file"; done
test "$(sha256sum "$code/scripts/run_mtu3d_objectnav_ab.py" | awk '{print $1}')" = 17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288
adapter_sha="$(sha256sum "$adapter" | awk '{print $1}')"
test "$adapter_sha" = 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
test "$adapter_sha" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$wrong_bank" | awk '{print $1}')" = a19f9b51b3222684a25643fa612a8bf7936fb8956f6154777ff3ed5e7acba238
if [[ "${OBJECTNAV_RECOVERY_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  printf '%s small reproduction preflight: PASS\n' "$version"
  exit 0
fi

mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
"$python" - "$out/preregistration.json" "$version" "$selection" "$adapter" "$task" "$indices" \
  "${conditions[*]}" "${modes[*]}" "${gpus[*]}" "$maximum_parallel_jobs" \
  "$code/scripts/mtu3d_objectnav_worker.py" \
  "$code/nav3r/navigation/zplusm_geometry.py" \
  "$root/code/stream3r/models/stream3r.py" \
  "$root/code/stream3r/stream3r/stream_session.py" <<'PY'
import hashlib,json,pathlib,sys
target,version,selection,adapter,task=pathlib.Path(sys.argv[1]),sys.argv[2],*map(pathlib.Path,sys.argv[3:6])
indices=[int(x) for x in sys.argv[6].split(',')]
conditions=sys.argv[7].split(); modes=sys.argv[8].split()
gpus=[int(x) for x in sys.argv[9].split()]; maximum_parallel_jobs=int(sys.argv[10])
worker,zplusm_geometry,stream3r_model,stream3r_session=map(pathlib.Path,sys.argv[11:15])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
payload={
 'schema':'nav3r-v182-v191-small-real-reproduction-preregistration/v1',
 'created_before_new_navigation_outcomes':True,
 'version':version,
 'purpose':'actual_habitat_execution_and_provenance_smoke_not_efficacy_evidence',
 'selection_sha256':sha(selection),'indices':indices,
 'conditions':conditions,'point_control_modes':modes,
 'gpu_mapping':gpus,'maximum_parallel_jobs':maximum_parallel_jobs,
 'gpu_mapping_matches_original_formal_shard_for_selected_indices':(
   str(__import__('os').environ.get(
     'OBJECTNAV_RECOVERY_GPU_MAPPING_MATCHES_ORIGINAL', '1'
   )) == '1'
 ),
 'adapter_sha256':sha(adapter),'task_adapter_sha256':sha(task),
 'runtime_source_sha256':{
   'scripts/mtu3d_objectnav_worker.py':sha(worker),
   'nav3r/navigation/zplusm_geometry.py':sha(zplusm_geometry),
   'external_stream3r/models/stream3r.py':sha(stream3r_model),
   'external_stream3r/stream3r/stream_session.py':sha(stream3r_session),
 },
 'navigation_metrics_are_not_pass_fail_thresholds':True,
 'required':['complete_records','paired_identities','chain_audit_passed','video_audit_passed'],
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY
sha256sum "$selection" "$adapter" "$report" "$task" "$aggregate" \
  "$code/scripts/run_objectnav_v26_eval_h100.sh" \
  "$code/scripts/run_mtu3d_objectnav_ab.py" \
  "$code/scripts/mtu3d_objectnav_worker.py" \
  "$code/nav3r/navigation/zplusm_geometry.py" \
  "$root/code/stream3r/models/stream3r.py" \
  "$root/code/stream3r/stream3r/stream_session.py" >"$out/input_sha256s.txt"
date -Is >"$out/launched_at.txt"

run_job() {
  local label="$1" mode="$2" policy="$3" active="$4" counterfactual="$5" gpu="$6"
  local target="$out/$label/gpu${gpu}_$(echo "$indices" | tr ',' '_')"
  local mechanism_arg="" report_arg="" aggregate_arg="" bank=""
  if [[ "$active" == 1 ]]; then
    mechanism_arg="$mechanism"; report_arg="$report"; aggregate_arg="$aggregate"
  fi
  [[ "$mode" == wrong_scene_* ]] && bank="$wrong_bank"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL="$mode" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$bank" \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$counterfactual" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

pids=(); all_pids=()
wait_batch() {
  local pid rc
  for pid in "${pids[@]}"; do
    if wait "$pid"; then rc=0; else rc=$?; fi
    printf '%s\t%s\n' "$pid" "$rc" >>"$out/job_exit_status.tsv"
  done
  pids=()
}
for slot in "${!conditions[@]}"; do
  run_job "${conditions[$slot]}" "${modes[$slot]}" "${policies[$slot]}" \
    "${actives[$slot]}" "${counterfactuals[$slot]}" "${gpus[$slot]}" &
  pids+=("$!"); all_pids+=("$!")
  if [[ "${#pids[@]}" -eq "$maximum_parallel_jobs" ]]; then wait_batch; fi
done
if [[ "${#pids[@]}" -gt 0 ]]; then wait_batch; fi
printf '%s\n' "${all_pids[@]}" >"$out/job_pids.txt"

# Habitat-Sim can raise SIGABRT during native interpreter teardown after every
# requested trajectory, record and video has already been flushed.  Never
# infer success from the process code alone: the unchanged chain/video audits
# below are the sole exception boundary.  Any early failure, missing identity,
# missing video or broken provenance still fails the smoke.

for slot in "${!conditions[@]}"; do
  label="${conditions[$slot]}"; mode="${modes[$slot]}"; policy="${policies[$slot]}"
  mapfile -t records < <(find "$out/$label" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 1
  audit_args=(--selection "$selection" --indices "$indices" --expected-control-mode "$mode" \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --expected-policy "$policy" \
    --output "$out/${label}_chain_audit.json")
  if [[ "$label" != baseline ]]; then
    audit_args+=(--expected-adapter-kind candidate_local_v182 \
      --expected-adapter-sha256 "$adapter_sha")
    [[ "$label" != raw_rgbd ]] && audit_args+=(--require-zplusm)
  fi
  video_args=()
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$out/${label}_video_audit.json"
done

summary_args=(--root "$out" --version "$version" --expected-episodes "$expected_episodes" \
  --expected-adapter-sha256 "$adapter_sha" --output "$out/smoke_result.json")
for condition in "${conditions[@]}"; do summary_args+=(--condition "$condition"); done
"$python" "$summary" "${summary_args[@]}"
date -Is >"$out/completed_at.txt"
printf '%s small real Habitat reproduction: PASS\n' "$version"
