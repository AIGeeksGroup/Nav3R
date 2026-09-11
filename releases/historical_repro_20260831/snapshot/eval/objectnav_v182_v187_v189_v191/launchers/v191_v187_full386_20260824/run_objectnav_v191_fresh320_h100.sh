#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
code="$runtime/staging/v183_active_class_safe_20260823/code"
evidence="$runtime/staging/v183_active_class_safe_20260823/evidence"
staging="$runtime/staging/v191_v187_full386_20260824"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$staging/v191_fresh320_selection.json"
full_selection="$staging/formal_v30_heldout386_selection.json"
prior_selection="$staging/v187_identity_fresh66_selection.json"
prereg="$staging/preregistration.json"
analyzer="$staging/analyze_objectnav_v191_full386.py"
prior_main="$runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823"
prior_controls="$runtime/objectnav_hm3d_v2/v189_v187_full_ablation66_r1_20260824"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
out="${OBJECTNAV_V191_ROOT:-$runtime/objectnav_hm3d_v2/v191_v187_fresh320_full386_r1_20260824}"

test ! -e "$out"
for file in "$selection" "$full_selection" "$prior_selection" "$prereg" "$analyzer" \
  "$prior_main/analysis.json" "$prior_controls/analysis.json" "$mechanism" \
  "$aggregate" "$task" "$adapter" "$report"; do
  test -s "$file"
done
jq -e '.schema == "nav3r-hm3d-objectnav-selection/v191-fresh320-of-full386" and .episode_count == 320 and .unique_scene_count == 14 and .prior_identity_overlap_count == 0 and .full_union_count == 386 and .navigation_metrics_read_or_used == false and .selection_sha256 == "38b60c35f4826343f6c2dc515e201c7548e08d9c4521f46b12ee3d70da8be243"' "$selection" >/dev/null
jq -e '.schema == "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout" and .episode_count == 386 and .unique_scene_count == 14' "$full_selection" >/dev/null
jq -e '.schema == "nav3r-objectnav-v191-full386-preregistration/v1" and .created_before_fresh320_outcomes == true and .conditions == ["baseline", "correct", "raw_rgbd"] and .primary_episode_count == 320' "$prereg" >/dev/null
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 123' "$aggregate" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$selection" | awk '{print $1}')" = 113b9f4d29a5da002295b65bfad5900643a8a27d63a9691bce6481d20c6dd057
test "$(sha256sum "$full_selection" | awk '{print $1}')" = fa896cfd5df88c32dacc3ccffb1414f087f1622b74867c51e68780a266692005
test "$(sha256sum "$prior_selection" | awk '{print $1}')" = 54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b
test "$(sha256sum "$prior_main/analysis.json" | awk '{print $1}')" = af8829cf9cc4cba92a832b93e279c24c3bb856757f81d80f4debdcd55074d5e7
test "$(sha256sum "$prior_controls/analysis.json" | awk '{print $1}')" = eefa9903414242c577ad35081ccc89a7600dd79682f2b82b693a735eef896a78
"$python" - "$code" "$staging" "$prereg" <<'PY'
import hashlib, json, pathlib, sys
code = pathlib.Path(sys.argv[1])
staging = pathlib.Path(sys.argv[2])
payload = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))
for name, expected in payload["code_sha256"].items():
    path = staging / name if name.startswith(("analyze_", "build_", "test_")) else code / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"code SHA drift for {name}: {actual} != {expected}")
PY
"$python" -m py_compile "$analyzer"
if [[ "${OBJECTNAV_V191_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  printf 'ObjectNav v191 fresh320/full386 preflight: PASS\n'
  exit 0
fi

mkdir -p "$out/logs"
cp "$selection" "$out/selection_fresh320.json"
cp "$full_selection" "$out/selection_full386.json"
cp "$prior_selection" "$out/selection_prior66.json"
cp "$prereg" "$out/preregistration.json"
sha256sum "$selection" "$full_selection" "$prior_selection" "$prereg" "$analyzer" \
  "$adapter" "$report" "$task" "$aggregate" > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

run_job() {
  local label="$1" gpu="$2" indices="$3"
  local policy mode active counterfactual target
  case "$label" in
    baseline)
      policy=mtu3d_baseline; mode=none; active=0; counterfactual=0 ;;
    correct)
      policy=nav3r_zplusm_mtu3d; mode=none; active=1; counterfactual=1 ;;
    raw_rgbd)
      policy=nav3r_zplusm_mtu3d; mode=raw_rgbd_ptv3; active=1; counterfactual=0 ;;
    *) return 2 ;;
  esac
  target="$out/$label/gpu${gpu}_$(echo "$indices" | tr ',' '_')"
  local mechanism_arg="" report_arg="" aggregate_arg=""
  if [[ "$active" == 1 ]]; then
    mechanism_arg="$mechanism"; report_arg="$report"; aggregate_arg="$aggregate"
  fi
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL="$mode" \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$counterfactual" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}_gpu${gpu}_$(echo "$indices" | tr ',' '_').log" 2>&1
}

# Sixteen persistent slots, four on each of GPU4/5/6/7.  Each slot owns a
# fixed 20-episode shard and runs the three conditions in a balanced rotation.
run_slot() {
  local slot="$1" gpu indices order label
  gpu=$((4 + slot % 4))
  indices="$(seq -s, $((slot * 20)) $((slot * 20 + 19)))"
  case $((slot % 3)) in
    0) order="baseline correct raw_rgbd" ;;
    1) order="correct raw_rgbd baseline" ;;
    2) order="raw_rgbd baseline correct" ;;
  esac
  for label in $order; do run_job "$label" "$gpu" "$indices"; done
}

pids=()
for slot in $(seq 0 15); do run_slot "$slot" & pids+=("$!"); done
printf '%s\n' "${pids[@]}" > "$out/slot_pids.txt"
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for label in baseline correct raw_rgbd; do
  mapfile -t records < <(find "$out/$label" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 16
  mode=none
  [[ "$label" == raw_rgbd ]] && mode=raw_rgbd_ptv3
  audit_args=(--selection "$selection" --indices 0-319 --expected-control-mode "$mode" \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --output "$out/${label}_chain_audit.json")
  if [[ "$label" == baseline ]]; then
    audit_args+=(--expected-policy mtu3d_baseline)
  else
    audit_args+=(--expected-policy nav3r_zplusm_mtu3d \
      --expected-adapter-kind candidate_local_v182 \
      --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")")
    [[ "$label" == correct ]] && audit_args+=(--require-zplusm)
  fi
  video_args=()
  for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$out/${label}_video_audit.json"
done
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$out/correct" --output "$out/correct_zplusm_summary.json" \
  >"$out/correct_zplusm_summary.stdout.json"

"$python" "$analyzer" \
  --new-root "$out" \
  --fresh-selection "$selection" \
  --full-selection "$full_selection" \
  --prior-selection "$prior_selection" \
  --prior-main-root "$prior_main" \
  --prior-control-root "$prior_controls" \
  --preregistration "$prereg" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
date -Is > "$out/completed_at.txt"
printf 'ObjectNav v191 identity-fresh320/full386: COMPLETE\n'
