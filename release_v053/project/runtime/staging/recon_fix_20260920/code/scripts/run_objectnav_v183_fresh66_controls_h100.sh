#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
evidence="$root/runtime/staging/v183_active_class_safe_20260823/evidence"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$evidence/v183_fresh66_selection.json"
prereg="$evidence/v183_objectnav_fresh66_controls_preregistration.json"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
main="$runtime/objectnav_hm3d_v2/v183_active_class_safe_identity_fresh66_r1_20260823"
out="${OBJECTNAV_V183_CONTROLS_ROOT:-$runtime/objectnav_hm3d_v2/v183_active_class_safe_identity_fresh66_controls_r1_20260823}"

test ! -e "$out"
for file in "$selection" "$prereg" "$mechanism" "$aggregate" "$task" "$adapter" "$report" "$main/analysis.json"; do
  test -s "$file"
done
jq -e '.positive_small_gain_gate.passed == true and .episode_count == 66' "$main/analysis.json" >/dev/null
jq -e '
  .schema == "nav3r-objectnav-v183-identity-fresh66-controls-preregistration/v1" and
  .created_before_control_outcomes == true and
  .conditions == ["pre_ptv3_axis_scramble", "ptv3_backbone_zero"] and
  .selection_internal_sha256 == "b6d0521aeb21a3d88b8750c5d2e0a08437f4497862613d58797752515a8a6ac0"
' "$prereg" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"

"$python" - "$code" "$prereg" <<'PY'
import hashlib,json,pathlib,sys
code=pathlib.Path(sys.argv[1]); prereg=pathlib.Path(sys.argv[2])
payload=json.loads(prereg.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in payload['code_sha256'].items():
    actual=sha(code/name)
    if actual != expected:
        raise SystemExit(f'code SHA drift for {name}: {actual} != {expected}')
PY

mkdir -p "$out/logs"
cp "$prereg" "$out/preregistration.json"
cp "$selection" "$out/selection.json"

run_job() {
  local label="$1" control="$2" gpu="$3" indices="$4"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$out/$label/gpu${gpu}" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 OBJECTNAV_V183_MECHANISM_REPORT="$mechanism" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}_gpu${gpu}.log" 2>&1
}

gpus=(4 5 6 7)
ranges=(0-16 17-33 34-49 50-65)
pids=()
for slot in "${!gpus[@]}"; do
  gpu="${gpus[$slot]}"; indices="${ranges[$slot]}"
  run_job coordinate pre_ptv3_axis_scramble "$gpu" "$indices" & pids+=("$!")
  run_job ptv3_zero ptv3_backbone_zero "$gpu" "$indices" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition in coordinate ptv3_zero; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 4
  expected_control=pre_ptv3_axis_scramble
  if [[ "$condition" == ptv3_zero ]]; then expected_control=ptv3_backbone_zero; fi
  audit_args=(--selection "$selection" --indices 0-65 \
    --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$expected_control" \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --expected-adapter-kind candidate_local_v182 \
    --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")" \
    --require-zplusm --minimum-zplusm-acceptance 0.0 \
    --output "$out/${condition}_chain_descriptive_audit.json")
  video_args=()
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" \
    --output "$out/${condition}_video_audit.json"
done

"$python" "$code/scripts/analyze_objectnav_v183_fresh66_controls.py" \
  --main-root "$main" --control-root "$out" --selection "$selection" \
  --preregistration "$out/preregistration.json" --output "$out/analysis.json" \
  >"$out/analysis.stdout.json"
printf 'ObjectNav v183 identity-fresh66 coordinate/PTv3-zero controls: COMPLETE\n'
